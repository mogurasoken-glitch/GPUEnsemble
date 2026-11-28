#!/usr/bin/env python3
"""Write a tiny random model with the gpt-oss architecture (GGUF), for checking the engine against llama.cpp.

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

    g = gguf.GGUFWriter(a.out, "gpt-oss")
    g.add_name("tiny random gpt-oss")
    g.add_context_length(a.ctx)
    g.add_embedding_length(n_embd)
    g.add_block_count(a.layers)
    g.add_feed_forward_length(a.ff)
    g.add_expert_feed_forward_length(a.ff)
    g.add_head_count(a.heads)
    g.add_head_count_kv(a.heads_kv)
    g.add_key_length(a.head_dim)
    g.add_value_length(a.head_dim)
    g.add_layer_norm_rms_eps(1e-5)
    g.add_expert_count(a.experts)
    g.add_expert_used_count(a.experts_used)
    g.add_sliding_window(a.window)
    g.add_rope_freq_base(150000.0)
    g.add_rope_dimension_count(a.head_dim)
    if a.yarn:
        g.add_rope_scaling_type(gguf.RopeScalingType.YARN)
        g.add_rope_scaling_factor(a.yarn)
        g.add_rope_scaling_orig_ctx_len(max(1, int(a.ctx / a.yarn)))
    g.add_file_type(gguf.LlamaFileType.ALL_F32)

    # A vocabulary llama.cpp accepts; the test feeds token ids, not text.
    tokens = [f"<t{i}>".encode() for i in range(a.vocab)]
    g.add_tokenizer_model("gpt2")
    g.add_tokenizer_pre("default")
    g.add_token_list(tokens)
    g.add_token_types([gguf.TokenType.NORMAL] * a.vocab)
    g.add_token_merges(["< t"])  # the gguf writer drops an empty list and llama.cpp wants the key
    g.add_bos_token_id(0)
    g.add_eos_token_id(1)
    g.add_add_bos_token(False)

    # GGUF stores the dimensions reversed: a numpy array [out, in] is ggml's {in, out}.
    g.add_tensor("token_embd.weight", w(a.vocab, n_embd, scale=0.5))
    g.add_tensor("output_norm.weight", ones(n_embd))
    g.add_tensor("output.weight", w(a.vocab, n_embd, scale=0.3))
    for i in range(a.layers):
        b = f"blk.{i}."
        g.add_tensor(b + "attn_norm.weight", ones(n_embd))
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


if __name__ == "__main__":
    raise SystemExit(main())
