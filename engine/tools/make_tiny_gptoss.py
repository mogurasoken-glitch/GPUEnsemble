#!/usr/bin/env python3
"""Write a tiny random model with the gpt-oss architecture (GGUF), or Qwen3's (--arch), for checking the engine against llama.cpp.

    python make_tiny_gptoss.py tiny.gguf --gguf-py <llama.cpp>/gguf-py [--layers 4] [--seed 1]

The weights are random F32, so the model says nothing sensible; what matters is that both programs
compute the same logits from it. Sizes are small enough for a CPU test of a few seconds.
"""
from __future__ import annotations

import argparse
import sys


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out")
    p.add_argument("--gguf-py", default=None, help="folder of llama.cpp's gguf-py (if the gguf package is not installed)")
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--embd", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--heads-kv", type=int, default=2)
    p.add_argument("--head-dim", type=int, default=16)
    p.add_argument("--ff", type=int, default=96)
    p.add_argument("--experts", type=int, default=8)
    p.add_argument("--experts-used", type=int, default=2)
    p.add_argument("--vocab", type=int, default=300)
    p.add_argument("--window", type=int, default=8, help="sliding window of every other layer, tokens")
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--yarn", type=float, default=0.0, help="rope scaling factor (yarn), 0 for none; gpt-oss uses 32")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--arch", choices=["gpt-oss", "qwen3moe", "qwen3", "qwen35", "qwen35moe", "qwen4exp"], default="gpt-oss",
                   help="the architecture written: gpt-oss (default), Qwen3 with experts (qwen3moe) or without (qwen3), "
                        "or Qwen3.5's without experts (qwen35) or with (qwen35moe): three of four layers have linear "
                        "attention with a state")
    p.add_argument("--merged", action="store_true",
                   help="qwen35: the matrices that read the same input are written as one (attn_qkv_gate, ssm_beta_alpha), "
                        "as newer conversions do")
    p.add_argument("--rope-dims", type=int, default=0, help="qwen35: dimensions of a head that are rotated (0: 8)")
    p.add_argument("--no-ple", action="store_true", help="qwen4exp: without the embedding of hashed token n-grams")
    p.add_argument("--top-k", type=int, default=8, help="qwen4exp: tokens the attention picks, in blocks of 4 (indexer.top_k)")
    p.add_argument("--flat-norms", action="store_true", help="qwen4exp: the norms of the streams as one row (as converted files have them)")
    p.add_argument("--ple-layer", type=int, default=0, help="qwen4exp: the layer with the n-gram embedding (one with linear attention)")
    p.add_argument("--split-table", action="store_true",
                   help="qwen4exp: the n-gram table in a second file, as the converted files have it (out must end in "
                        "-00001-of-00002.gguf)")
    p.add_argument("--mixed-experts", action="store_true",
                   help="qwen4exp: the experts of every other layer (the last one among them) in 16 bits")
    p.add_argument("--mtp", action="store_true",
                   help="qwen4exp: one more block after the model's own that drafts the token after next "
                        "(nextn_predict_layers 1, llama.cpp's MTP), as some converted files carry it")
    p.add_argument("--pre", default="default", help="the tokenizer's name (tokenizer.ggml.pre), e.g. qwen4")
    p.add_argument("--no-qsa", action="store_true", help="qwen4exp: the attention looks at the whole context (no compress ratios)")
    p.add_argument("--tied", action="store_true", help="qwen3, qwen3moe: no output matrix (the token embeddings are used)")
    a = p.parse_args()
    if a.gguf_py:
        sys.path.insert(0, a.gguf_py)
    import gguf
    import numpy as np

    rng = np.random.default_rng(a.seed)
    n_embd, n_q, n_kv = a.embd, a.heads * a.head_dim, a.heads_kv * a.head_dim

    def w(*shape: int, scale: float = 0.08) -> "np.ndarray":
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def ones(n: int) -> "np.ndarray":
        return (1.0 + rng.standard_normal(n) * 0.05).astype(np.float32)

    if a.arch == "qwen4exp":
        return qwen4exp(a, gguf, np, w, ones)
    oai, moe, q35 = a.arch == "gpt-oss", a.arch in ("gpt-oss", "qwen3moe", "qwen35moe"), a.arch.startswith("qwen35")
    g = gguf.GGUFWriter(a.out, a.arch)
    g.add_name("tiny random " + a.arch)
    g.add_context_length(a.ctx)
    g.add_embedding_length(n_embd)
    g.add_block_count(a.layers)
    g.add_feed_forward_length(a.ff)
    if moe:
        g.add_expert_feed_forward_length(a.ff)
    if a.arch == "qwen35moe":
        g.add_expert_shared_feed_forward_length(a.ff + 8)
    g.add_head_count(a.heads)
    g.add_head_count_kv(a.heads_kv)
    g.add_key_length(a.head_dim)
    g.add_value_length(a.head_dim)
    g.add_layer_norm_rms_eps(1e-5)
    if moe:
        g.add_expert_count(a.experts)
        g.add_expert_used_count(a.experts_used)
    if oai:
        g.add_sliding_window(a.window)
    g.add_rope_freq_base(150000.0)
    g.add_rope_dimension_count((a.rope_dims or 8) if q35 else a.head_dim)
    # Qwen3.5's linear attention (a gated delta net): sizes small enough for a test
    s_dim, k_heads, v_heads, conv = 8, 2, 4, 4
    key_dim, value_dim = s_dim * k_heads, s_dim * v_heads
    if q35:
        pairs = (a.rope_dims or 8) // 2
        g.add_rope_dimension_sections([pairs - 2 * (pairs // 3), pairs // 3, pairs // 3, 0])
        g.add_ssm_conv_kernel(conv)
        g.add_ssm_inner_size(value_dim)
        g.add_ssm_state_size(s_dim)
        g.add_ssm_time_step_rank(v_heads)
        g.add_ssm_group_count(k_heads)
        g.add_full_attention_interval(4)
    if a.yarn:
        g.add_rope_scaling_type(gguf.RopeScalingType.YARN)
        g.add_rope_scaling_factor(a.yarn)
        g.add_rope_scaling_orig_ctx_len(max(1, int(a.ctx / a.yarn)))
    g.add_file_type(gguf.LlamaFileType.ALL_F32)

    # A vocabulary llama.cpp accepts; the test feeds token ids, not text.
    tokens = [f"<t{i}>".encode() for i in range(a.vocab)]
    g.add_tokenizer_model("gpt2")
    g.add_tokenizer_pre(a.pre)
    g.add_token_list(tokens)
    g.add_token_types([gguf.TokenType.NORMAL] * a.vocab)
    g.add_token_merges(["< t"])  # the gguf writer drops an empty list and llama.cpp wants the key
    g.add_bos_token_id(0)
    g.add_eos_token_id(1)
    g.add_add_bos_token(False)

    # GGUF stores the dimensions reversed: a numpy array [out, in] is ggml's {in, out}.
    g.add_tensor("token_embd.weight", w(a.vocab, n_embd, scale=0.5))
    g.add_tensor("output_norm.weight", ones(n_embd))
    if oai or not a.tied:  # (--tied: for the Qwen architectures)
        g.add_tensor("output.weight", w(a.vocab, n_embd, scale=0.3))
    for i in range(a.layers):
        b = f"blk.{i}."
        g.add_tensor(b + "attn_norm.weight", ones(n_embd))
        if q35:
            g.add_tensor(b + "post_attention_norm.weight", ones(n_embd))
            if (i + 1) % 4 != 0:
                qkv, gate = w(2 * key_dim + value_dim, n_embd), w(value_dim, n_embd)
                beta, alpha = w(v_heads, n_embd, scale=0.3), w(v_heads, n_embd, scale=0.3)
                if a.merged:
                    g.add_tensor(b + "attn_qkv_gate.weight", np.concatenate([qkv, gate]))
                    g.add_tensor(b + "ssm_beta_alpha.weight", np.concatenate([beta, alpha]))
                else:
                    g.add_tensor(b + "attn_qkv.weight", qkv)
                    g.add_tensor(b + "attn_gate.weight", gate)
                    g.add_tensor(b + "ssm_beta.weight", beta)
                    g.add_tensor(b + "ssm_alpha.weight", alpha)
                g.add_tensor(b + "ssm_conv1d.weight", w(2 * key_dim + value_dim, conv, scale=0.3))
                g.add_tensor(b + "ssm_dt.bias", w(v_heads, scale=0.5))
                g.add_tensor(b + "ssm_a", -np.exp(w(v_heads, scale=0.5)))
                g.add_tensor(b + "ssm_norm.weight", ones(s_dim))
                g.add_tensor(b + "ssm_out.weight", w(n_embd, value_dim))
            else:
                # the query matrix also gives a gate for each dimension of each head
                g.add_tensor(b + "attn_q.weight", w(2 * n_q, n_embd))
                g.add_tensor(b + "attn_k.weight", w(n_kv, n_embd))
                g.add_tensor(b + "attn_v.weight", w(n_kv, n_embd))
                g.add_tensor(b + "attn_output.weight", w(n_embd, n_q))
                g.add_tensor(b + "attn_q_norm.weight", ones(a.head_dim))
                g.add_tensor(b + "attn_k_norm.weight", ones(a.head_dim))
            if moe:
                g.add_tensor(b + "ffn_gate_inp.weight", w(a.experts, n_embd, scale=0.3))
                g.add_tensor(b + "ffn_gate_exps.weight", w(a.experts, a.ff, n_embd))
                g.add_tensor(b + "ffn_up_exps.weight", w(a.experts, a.ff, n_embd))
                g.add_tensor(b + "ffn_down_exps.weight", w(a.experts, n_embd, a.ff))
                # the block every token passes, and its gate
                g.add_tensor(b + "ffn_gate_inp_shexp.weight", w(n_embd, scale=0.3))
                g.add_tensor(b + "ffn_gate_shexp.weight", w(a.ff + 8, n_embd))
                g.add_tensor(b + "ffn_up_shexp.weight", w(a.ff + 8, n_embd))
                g.add_tensor(b + "ffn_down_shexp.weight", w(n_embd, a.ff + 8))
                continue
            g.add_tensor(b + "ffn_gate.weight", w(a.ff, n_embd))
            g.add_tensor(b + "ffn_up.weight", w(a.ff, n_embd))
            g.add_tensor(b + "ffn_down.weight", w(n_embd, a.ff))
            continue
        if not oai:
            # Qwen3: no biases and no sinks, a norm of the queries and of the keys, the experts (or one
            # feed-forward block) without biases
            g.add_tensor(b + "ffn_norm.weight", ones(n_embd))
            g.add_tensor(b + "attn_q.weight", w(n_q, n_embd))
            g.add_tensor(b + "attn_k.weight", w(n_kv, n_embd))
            g.add_tensor(b + "attn_v.weight", w(n_kv, n_embd))
            g.add_tensor(b + "attn_output.weight", w(n_embd, n_q))
            g.add_tensor(b + "attn_q_norm.weight", ones(a.head_dim))
            g.add_tensor(b + "attn_k_norm.weight", ones(a.head_dim))
            if moe:
                g.add_tensor(b + "ffn_gate_inp.weight", w(a.experts, n_embd, scale=0.3))
                g.add_tensor(b + "ffn_gate_exps.weight", w(a.experts, a.ff, n_embd))
                g.add_tensor(b + "ffn_up_exps.weight", w(a.experts, a.ff, n_embd))
                g.add_tensor(b + "ffn_down_exps.weight", w(a.experts, n_embd, a.ff))
            else:
                g.add_tensor(b + "ffn_gate.weight", w(a.ff, n_embd))
                g.add_tensor(b + "ffn_up.weight", w(a.ff, n_embd))
                g.add_tensor(b + "ffn_down.weight", w(n_embd, a.ff))
            continue
        g.add_tensor(b + "post_attention_norm.weight", ones(n_embd))
        g.add_tensor(b + "attn_q.weight", w(n_q, n_embd))
        g.add_tensor(b + "attn_q.bias", w(n_q))
        g.add_tensor(b + "attn_k.weight", w(n_kv, n_embd))
        g.add_tensor(b + "attn_k.bias", w(n_kv))
        g.add_tensor(b + "attn_v.weight", w(n_kv, n_embd))
        g.add_tensor(b + "attn_v.bias", w(n_kv))
        g.add_tensor(b + "attn_output.weight", w(n_embd, n_q))
        g.add_tensor(b + "attn_output.bias", w(n_embd))
        g.add_tensor(b + "attn_sinks.weight", w(a.heads, scale=0.5))
        g.add_tensor(b + "ffn_gate_inp.weight", w(a.experts, n_embd, scale=0.3))
        g.add_tensor(b + "ffn_gate_inp.bias", w(a.experts, scale=0.3))
        g.add_tensor(b + "ffn_gate_exps.weight", w(a.experts, a.ff, n_embd))
        g.add_tensor(b + "ffn_gate_exps.bias", w(a.experts, a.ff))
        g.add_tensor(b + "ffn_up_exps.weight", w(a.experts, a.ff, n_embd))
        g.add_tensor(b + "ffn_up_exps.bias", w(a.experts, a.ff))
        g.add_tensor(b + "ffn_down_exps.weight", w(a.experts, n_embd, a.ff))
        g.add_tensor(b + "ffn_down_exps.bias", w(a.experts, n_embd))
    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_tensors_to_file()
    g.close()
    print(f"wrote {a.out}")
    return 0


def qwen4exp(a, gguf, np, w, ones) -> int:
    """Qwen3.8-Flash-Next's architecture (llama.cpp src/models/qwen4exp.cpp): parallel residual streams mixed
    before each block instead of layer norms (hyper-connections), linear attention in three of four layers,
    attention over selected blocks of the context in the fourth (an indexer scores them), experts with a
    block every token passes, and in one layer an embedding of hashed token n-grams."""
    n_embd, hc, lr = a.embd, 2, 4
    n_q, n_kv = a.heads * a.head_dim, a.heads_kv * a.head_dim
    s_dim, k_heads, v_heads, conv = 8, 2, 4, 4
    key_dim, value_dim = s_dim * k_heads, s_dim * v_heads
    idx_heads, idx_dim, ratio, top_k = 2, 8, 4, a.top_k
    ple_ngram, ple_per, ple_kern, ple_vocab = 3, 2, 3, 50
    ple_heads = (ple_ngram - 1) * ple_per
    ple_dim = n_embd // ple_heads
    g = gguf.GGUFWriter(a.out, a.arch)
    g.add_name("tiny random " + a.arch)
    g.add_context_length(a.ctx)
    g.add_embedding_length(n_embd)
    n_blocks = a.layers + (1 if a.mtp else 0)
    g.add_block_count(n_blocks)
    if a.mtp:
        g.add_nextn_predict_layers(1)
    g.add_feed_forward_length(a.ff)
    g.add_expert_feed_forward_length(a.ff)
    g.add_expert_shared_feed_forward_length(a.ff + 8)
    g.add_head_count(a.heads)
    g.add_head_count_kv(a.heads_kv)
    g.add_key_length(a.head_dim)
    g.add_value_length(a.head_dim)
    g.add_layer_norm_rms_eps(1e-5)
    g.add_expert_count(a.experts)
    g.add_expert_used_count(a.experts_used)
    g.add_rope_freq_base(150000.0)
    g.add_rope_dimension_count(a.rope_dims or 8)
    pairs = (a.rope_dims or 8) // 2
    g.add_rope_dimension_sections([pairs - 2 * (pairs // 3), pairs // 3, pairs // 3, 0])
    g.add_ssm_conv_kernel(conv)
    g.add_ssm_inner_size(value_dim)
    g.add_ssm_state_size(s_dim)
    g.add_ssm_time_step_rank(v_heads)
    g.add_ssm_group_count(k_heads)
    g.add_full_attention_interval(4)
    g.add_hyper_connection_count(hc)
    g.add_hyper_connection_low_rank(lr)
    g.add_indexer_head_count(idx_heads)
    g.add_indexer_key_length(idx_dim)
    g.add_indexer_top_k(top_k)
    g.add_attention_compress_ratios([ratio if ((i + 1) % 4 == 0 or i == a.layers) and not a.no_qsa else 0 for i in range(n_blocks)])
    if not a.no_ple:
        g.add_ple_layers([a.ple_layer])
        g.add_ple_ngram_size(ple_ngram)
        g.add_ple_heads_per_ngram(ple_per)
        g.add_ple_conv_kernel(ple_kern)
        g.add_ple_eos_token_id(1)
        g.add_ple_layer_multipliers([2654435761, 40503, 2246822519][:ple_ngram])
        g.add_ple_head_offsets([h * ple_vocab for h in range(ple_heads)])
        g.add_ple_head_vocab_sizes([ple_vocab - h for h in range(ple_heads)])
        g.add_embedding_length_per_layer_input(ple_dim)
    g.add_file_type(gguf.LlamaFileType.ALL_F32)

    tokens = [f"<t{i}>".encode() for i in range(a.vocab)]
    g.add_tokenizer_model("gpt2")
    g.add_tokenizer_pre(a.pre)
    g.add_token_list(tokens)
    g.add_token_types([gguf.TokenType.NORMAL] * a.vocab)
    g.add_token_merges(["< t"])
    g.add_bos_token_id(0)
    g.add_eos_token_id(1)
    g.add_add_bos_token(False)

    def near_ones(*shape: int) -> "np.ndarray":
        ones = (1.0 + w(*shape, scale=0.1)).astype(np.float32)
        return ones.reshape(-1) if a.arch == "qwen4exp" and a.flat_norms and len(shape) == 2 else ones

    g.add_tensor("token_embd.weight", w(a.vocab, n_embd, scale=0.5))
    if not a.no_ple:
        table = w(ple_heads * ple_vocab, ple_dim, scale=0.5)
        if a.split_table:
            first = "-00001-of-00002.gguf"
            if not a.out.endswith(first):
                raise SystemExit("--split-table: the name must end in " + first)
            g2 = gguf.GGUFWriter(a.out[:-len(first)] + "-00002-of-00002.gguf", a.arch)
            g2.add_uint16("split.no", 1)
            g2.add_uint16("split.count", 2)
            g2.add_int32("split.tensors.count", -1)  # (filled in below, in the first file only; llama.cpp reads it there)
            g2.add_tensor("per_layer_token_embd.weight", table)
            g2.write_header_to_file()
            g2.write_kv_data_to_file()
            g2.write_tensors_to_file()
            g2.close()
        else:
            g.add_tensor("per_layer_token_embd.weight", table)
    g.add_tensor("output_hc_norm.weight", near_ones(hc, n_embd))
    g.add_tensor("output_hc_down.weight", w(lr, hc * n_embd, scale=0.2))
    g.add_tensor("output_hc_up.weight", w(hc * n_embd, lr, scale=0.2))
    if not a.tied:
        g.add_tensor("output.weight", w(a.vocab, n_embd, scale=0.3))
    for i in range(n_blocks):
        b = f"blk.{i}."
        if i == a.layers:
            # the drafting block: a layer with full attention that reads the model's residual streams and the
            # embedding of the token just chosen through eh_proj, and has a head mixer of its own
            g.add_tensor(b + "nextn.eh_proj.weight", w(n_embd, 2 * n_embd, scale=0.3))
            g.add_tensor(b + "nextn.enorm.weight", near_ones(n_embd))
            g.add_tensor(b + "nextn.hnorm.weight", near_ones(hc, n_embd))
            g.add_tensor(b + "nextn.hc_head_norm.weight", near_ones(hc, n_embd))
            g.add_tensor(b + "nextn.hc_head_down.weight", w(lr, hc * n_embd, scale=0.2))
            g.add_tensor(b + "nextn.hc_head_up.weight", w(hc * n_embd, lr, scale=0.2))
        for part in ("attn", "ffn"):
            g.add_tensor(b + f"hc_{part}_norm.weight", near_ones(hc, n_embd))
            g.add_tensor(b + f"hc_{part}_up.weight", w(hc * n_embd, lr, scale=0.2))
            down, inject = w(lr, hc * n_embd, scale=0.2), w(hc, hc * n_embd, scale=0.2)
            if a.merged:
                g.add_tensor(b + f"hc_{part}_down_inject.weight", np.concatenate([down, inject]))
            else:
                g.add_tensor(b + f"hc_{part}_down.weight", down)
                g.add_tensor(b + f"hc_{part}_inject.weight", inject)
        if (i + 1) % 4 != 0 and i != a.layers:
            qkv, gate = w(2 * key_dim + value_dim, n_embd), w(value_dim, n_embd)
            beta, alpha = w(v_heads, n_embd, scale=0.3), w(v_heads, n_embd, scale=0.3)
            if a.merged:
                g.add_tensor(b + "attn_qkv_gate.weight", np.concatenate([qkv, gate]))
                g.add_tensor(b + "ssm_beta_alpha.weight", np.concatenate([beta, alpha]))
            else:
                g.add_tensor(b + "attn_qkv.weight", qkv)
                g.add_tensor(b + "attn_gate.weight", gate)
                g.add_tensor(b + "ssm_beta.weight", beta)
                g.add_tensor(b + "ssm_alpha.weight", alpha)
            g.add_tensor(b + "ssm_conv1d.weight", w(2 * key_dim + value_dim, conv, scale=0.3))
            g.add_tensor(b + "ssm_dt.bias", w(v_heads, scale=0.5))
            g.add_tensor(b + "ssm_a", -np.exp(w(v_heads, scale=0.5)))
            g.add_tensor(b + "ssm_norm.weight", ones(s_dim))
            g.add_tensor(b + "ssm_out.weight", w(n_embd, value_dim))
        else:
            g.add_tensor(b + "attn_q.weight", w(2 * n_q, n_embd))
            g.add_tensor(b + "attn_k.weight", w(n_kv, n_embd))
            g.add_tensor(b + "attn_v.weight", w(n_kv, n_embd))
            g.add_tensor(b + "attn_output.weight", w(n_embd, n_q))
            g.add_tensor(b + "attn_q_norm.weight", ones(a.head_dim))
            g.add_tensor(b + "attn_k_norm.weight", ones(a.head_dim))
            g.add_tensor(b + "indexer.q_proj.weight", w(idx_heads * idx_dim, n_embd, scale=0.3))
            g.add_tensor(b + "indexer.k_proj.weight", w(idx_dim, n_embd, scale=0.3))
            g.add_tensor(b + "indexer.q_norm.weight", near_ones(idx_dim))
            g.add_tensor(b + "indexer.k_norm.weight", near_ones(idx_dim))
        if i == a.ple_layer and not a.no_ple:
            g.add_tensor(b + "ple_key.weight", w(hc * n_embd, n_embd, scale=0.2))
            g.add_tensor(b + "ple_value.weight", w(n_embd, n_embd, scale=0.2))
            for name in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"):
                g.add_tensor(b + name + ".weight", near_ones(hc, n_embd))
            g.add_tensor(b + "ple_conv1d.weight", w(hc * n_embd, ple_kern, scale=0.3))
        g.add_tensor(b + "ffn_gate_inp.weight", w(a.experts, n_embd, scale=0.3))
        # (--mixed-experts: every other layer keeps its experts in 16 bits, as real files mix types by layer)
        kind = np.float16 if a.mixed_experts and i % 2 == (a.layers - 1) % 2 else np.float32
        g.add_tensor(b + "ffn_gate_exps.weight", w(a.experts, a.ff, n_embd).astype(kind))
        g.add_tensor(b + "ffn_up_exps.weight", w(a.experts, a.ff, n_embd).astype(kind))
        g.add_tensor(b + "ffn_down_exps.weight", w(a.experts, n_embd, a.ff).astype(kind))
        g.add_tensor(b + "ffn_gate_inp_shexp.weight", w(n_embd, scale=0.3))
        g.add_tensor(b + "ffn_gate_shexp.weight", w(a.ff + 8, n_embd))
        g.add_tensor(b + "ffn_up_shexp.weight", w(a.ff + 8, n_embd))
        g.add_tensor(b + "ffn_down_shexp.weight", w(n_embd, a.ff + 8))
    if a.arch == "qwen4exp" and a.split_table and not a.no_ple:
        g.add_uint16("split.no", 0)
        g.add_uint16("split.count", 2)
        g.add_int32("split.tensors.count", sum(len(t) for t in g.tensors) + 1)
    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_tensors_to_file()
    g.close()
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
