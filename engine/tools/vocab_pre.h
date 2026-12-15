// Tokenizer names (tokenizer.ggml.pre) this llama.cpp does not know yet, each with the name of the same
// rule it does know. "qwen4" (Qwen4-35B-A3B) came with llama.cpp b12969 as the "qwen35" rule plus
// ignore_merges; b12375 tokenizes 44 of 44 test texts the same with "qwen35" (the planner passes
// llama-server the same override, llamacpp.PRE_TOKENIZER_ALIASES).
#pragma once

#include "gguf.h"
#include "llama.h"

#include <cstring>
#include <string>
#include <vector>

// The overrides to load `path` with (empty: none needed); pass .data() as kv_overrides when not empty.
inline std::vector<llama_model_kv_override> vocab_pre_overrides(const std::string & path) {
    std::vector<llama_model_kv_override> out;
    gguf_init_params ip = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), ip);
    if (g == nullptr) {
        return out;
    }
    const int64_t key = gguf_find_key(g, "tokenizer.ggml.pre");
    std::string pre = key >= 0 && gguf_get_kv_type(g, key) == GGUF_TYPE_STRING ? gguf_get_val_str(g, key) : "";
    gguf_free(g);
    if (pre == "qwen4") {
        llama_model_kv_override o = {};
        o.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        strcpy(o.key, "tokenizer.ggml.pre");
        strcpy(o.val_str, "qwen35");
        out.push_back(o);
        out.push_back(llama_model_kv_override{});  // (an empty key ends the list)
    }
    return out;
}
