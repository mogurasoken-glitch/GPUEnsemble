// gpue-server: the engine behind an OpenAI-compatible chat endpoint (the first part of M3).
//
// The engine computes the logits. The tokenizer, the chat template with its output parser and the
// samplers are llama.cpp's (its `llama` and `common` libraries); the weights are not loaded a second time,
// only the vocabulary. One request runs at a time. The tokens of the last request stay in the keys and
// values, so a conversation that goes on only reads what is new.
//
// Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (with and without "stream"; with
// "tools", "tool_choice", "response_format" and "grammar" the answer is held to the format the chat
// template gives for them).

#include "gpue.h"
#ifdef GGML_USE_RPC
#include "ggml-rpc.h"
#endif

#include "chat.h"
#include "common.h"
#include "json-schema-to-grammar.h"
#include "json.h"
#include "llama.h"
#include "reasoning-budget.h"

#include "ggml-backend.h"

#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <functional>
#include <climits>
#include <cmath>
#include <map>
#include <memory>
#include <future>
#include <functional>
#include <condition_variable>
#include <thread>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using json = common_json;

std::vector<std::string> pieces(const std::string & text, char sep) {
    std::vector<std::string> out;
    size_t from = 0;
    while (from <= text.size()) {
        const size_t to = std::min(text.find(sep, from), text.size());
        if (to > from) {
            out.push_back(text.substr(from, to - from));
        }
        from = to + 1;
    }
    return out;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// how many bytes at the end of `s` belong to a character that is not complete yet
size_t incomplete_utf8_tail(const std::string & s) {
    const size_t n = s.size();
    for (size_t back = 1; back <= 4 && back <= n; back++) {
        const unsigned char c = (unsigned char) s[n - back];
        if ((c & 0xC0) == 0x80) {
            continue;  // a continuation byte: look further back for the lead
        }
        const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        return need > back ? back : 0;
    }
    return 0;
}

struct request_error : std::runtime_error {
    int status;
    request_error(int status, const std::string & what) : std::runtime_error(what), status(status) {}
};

json error_json(const std::string & message, const char * type) {
    return json{{"error", {{"message", message}, {"type", type}}}};
}

// One thread that computes for every request. The HTTP library answers each request on a thread of its
// pool, and the CPU backend's worker threads (OpenMP) belong to the thread that calls it: computing on
// the request's own thread left a new set of them behind for every pool thread a request came in on
// (development PC: 15 more threads after each question, 480 after a dozen), each set starting cold.
struct one_thread {
    std::thread             worker;
    std::mutex              mutex;
    std::condition_variable changed;
    std::function<void()>   job;
    bool                    waiting = false, stop = false;

    one_thread() : worker([this] {
        for (;;) {
            std::function<void()> mine;
            {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait(lock, [this] { return waiting || stop; });
                if (!waiting) {
                    return;
                }
                mine = std::move(job);
                waiting = false;
            }
            mine();
        }
    }) {}
    ~one_thread() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        changed.notify_all();
        worker.join();
    }
    // Runs f on the thread and returns what it returns (or throws what it throws). One caller at a time.
    template <class F>
    auto run(F && f) -> decltype(f()) {
        std::packaged_task<decltype(f())()> task(std::forward<F>(f));
        auto result = task.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex);
            job = [&task] { task(); };
            waiting = true;
        }
        changed.notify_all();
        return result.get();
    }
};

// Everything a request needs; the mutex makes requests take turns.
struct engine {
    gpue::model                     m;
    std::vector<ggml_backend_t>     backends;
    std::unique_ptr<gpue::pipeline> pipe;
    llama_model *                   vocab_model = nullptr;
    const llama_vocab *             vocab       = nullptr;
    common_chat_templates_ptr       tmpls;
    std::string                     name;
    int                             n_ctx = 0;
    int                             chunk = 0;
    std::mutex                      busy;
    one_thread                      compute;  // every decode runs here
    std::vector<int32_t>            read;  // the tokens whose keys and values the pipeline holds
    // totals since the start, for /metrics (the names and meanings are llama-server's)
    std::atomic<int64_t>            prompt_tokens{0}, prompt_us{0}, made_tokens{0}, made_us{0};
    std::atomic<int>                busy_now{0};
};

struct sampling {
    // llama-server's defaults, so the same request gives the same kind of answer on both
    float    temperature = 0.8f;
    float    top_p       = 0.95f;
    int      top_k       = 40;
    uint32_t seed        = LLAMA_DEFAULT_SEED;
};

struct outcome {
    common_chat_msg msg;
    std::string     finish = "stop";
    int             n_prompt = 0, n_cached = 0, n_made = 0;
    double          prompt_s = 0, made_s = 0;
    double          sample_s = 0, parse_s = 0;  // of made_s: choosing the tokens, reading the text made so far
    // of made_s, for the tokens the engine computed one at a time: the whole graph of a token, of that the
    // experts in RAM (0 unless groups of processors compute them), and what is done before the graph
    int             n_single = 0;
    double          graph_s = 0, expert_s = 0, before_s = 0;
};

llama_sampler * make_sampler(const sampling & s) {
    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (s.temperature <= 0) {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        return chain;
    }
    if (s.top_k > 0) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(s.top_k));
    }
    if (s.top_p < 1.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(s.top_p, 1));
    }
    llama_sampler_chain_add(chain, llama_sampler_init_temp(s.temperature));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(s.seed));
    return chain;
}

// What chooses the tokens of an answer: the chain of the request's settings and, when the chat template
// gives one, a grammar (the format of a tool call, a JSON schema, a grammar of the request). It works as
// llama.cpp's common_sampler does; that one reads its logits from a llama_context, which the engine does
// not have.
struct chooser {
    llama_sampler * chain   = nullptr;
    llama_sampler * grmr    = nullptr;
    // tells whether the answer is inside its thinking: a grammar that waits for its trigger ("lazy",
    // tool calls the model may or may not make) is not applied meanwhile
    llama_sampler * rbudget = nullptr;
    bool            lazy    = false;
    std::vector<llama_token_data> cand;
    // for checks without a real model (GPUE_SERVER_TEST): the tokens the model is made to prefer, one for
    // each step, then the end of the answer; the grammar still has the last word
    std::vector<llama_token> script;
    size_t                   script_at = 0;
    llama_token              script_end = LLAMA_TOKEN_NULL;

    chooser() = default;
    chooser(const chooser &) = delete;
    chooser & operator=(const chooser &) = delete;
    ~chooser() {
        if (chain)   llama_sampler_free(chain);
        if (grmr)    llama_sampler_free(grmr);
        if (rbudget) llama_sampler_free(rbudget);
    }

    bool grammar_applies() const {
        if (grmr == nullptr) {
            return false;
        }
        if (rbudget == nullptr || !lazy) {
            return true;
        }
        const common_reasoning_budget_state state = common_reasoning_budget_get_state(rbudget);
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }

    llama_token_data_array all(const std::vector<float> & logits) {
        cand.resize(logits.size());
        for (size_t i = 0; i < logits.size(); i++) {
            cand[i] = llama_token_data{(llama_token) i, logits[i], 0.0f};
        }
        const llama_token wanted = script_at < script.size() ? script[script_at] : script_end;
        if (wanted >= 0 && (size_t) wanted < cand.size()) {
            cand[wanted].logit = *std::max_element(logits.begin(), logits.end()) + 1000.0f;
        }
        return {cand.data(), cand.size(), -1, false};
    }

    // The token for these logits; it counts as made (the grammar and the chain move on).
    int32_t pick(const std::vector<float> & logits) {
        llama_token_data_array arr = all(logits);
        if (rbudget) llama_sampler_apply(rbudget, &arr);
        llama_sampler_apply(chain, &arr);
        if (arr.selected < 0 || (size_t) arr.selected >= arr.size) {
            throw std::runtime_error("the sampler chose no token");
        }
        llama_token tok = arr.data[arr.selected].id;
        if (grammar_applies()) {
            // the chain's choice stands when the grammar allows it; otherwise the grammar goes first
            llama_token_data       one     = {tok, 1.0f, 0.0f};
            llama_token_data_array one_arr = {&one, 1, -1, false};
            llama_sampler_apply(grmr, &one_arr);
            if (one_arr.data[0].logit == -INFINITY) {
                arr = all(logits);
                if (rbudget) llama_sampler_apply(rbudget, &arr);
                llama_sampler_apply(grmr, &arr);
                llama_sampler_apply(chain, &arr);
                if (arr.selected < 0 || (size_t) arr.selected >= arr.size) {
                    throw std::runtime_error("the grammar allows no token here");
                }
                tok = arr.data[arr.selected].id;
            }
        }
        const bool to_grammar = grammar_applies();  // (before the thinking state moves on)
        if (rbudget) {
            llama_sampler_accept(rbudget, tok);
            // the thinking has just ended: its end may be what the grammar waits for
            if (grmr && !to_grammar && common_reasoning_budget_get_state(rbudget) == REASONING_BUDGET_DONE) {
                if (const llama_tokens * end = common_reasoning_budget_get_end_match(rbudget)) {
                    for (const llama_token t : *end) {
                        llama_sampler_accept(grmr, t);
                    }
                }
            }
        }
        if (grmr && to_grammar) {
            llama_sampler_accept(grmr, tok);
        }
        llama_sampler_accept(chain, tok);
        script_at++;
        return tok;
    }
};

// The grammar of a chat request, set up as common_sampler_init does.
void add_grammar(chooser & c, const llama_vocab * vocab, const common_chat_session & chat, const common_chat_templates_inputs & in) {
    common_params_sampling sp;
    chat.apply_sampling(sp);
    if (sp.grammar.empty()) {
        // the template made no grammar of its own (gpt-oss with a "grammar" of the request): the request's
        // grammar holds from the first token of the answer, as in llama-server
        if (!in.json_schema.empty()) {
            sp.grammar      = {COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT, json_schema_to_grammar(json::parse(in.json_schema))};
            sp.grammar_lazy = false;
        } else if (!in.grammar.empty()) {
            sp.grammar      = {COMMON_GRAMMAR_TYPE_USER, in.grammar};
            sp.grammar_lazy = false;
        }
    }
    const std::string & text = common_grammar_value(sp.grammar);
    if (getenv("GPUE_SERVER_DEBUG") != nullptr) {
        fprintf(stderr, "gpue-server: format %s, grammar of %zu bytes%s, %zu triggers, thinking \"%s\"\n%s\n", common_chat_format_name(chat.format()),
                text.size(), sp.grammar_lazy ? " (waits for a trigger)" : "", sp.grammar_triggers.size(), chat.thinking_start_tag().c_str(),
                text.c_str());
    }
    if (text.empty()) {
        return;
    }
    if (text.compare(0, 11, "%llguidance") == 0) {
        throw request_error(400, "grammars for llguidance are not supported");
    }
    std::vector<std::string> patterns;
    std::vector<llama_token> tokens;
    for (const common_grammar_trigger & trigger : sp.grammar_triggers) {
        switch (trigger.type) {
            case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                patterns.push_back(regex_escape(trigger.value));
                break;
            case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                patterns.push_back(trigger.value);
                break;
            case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL: {
                const std::string & pattern = trigger.value;
                patterns.push_back(pattern.empty() ? "^$"
                        : (pattern.front() != '^' ? "^" : "") + pattern + (pattern.back() != '$' ? "$" : ""));
                break;
            }
            case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                tokens.push_back(trigger.token);
                break;
            default:
                throw std::runtime_error("a grammar trigger of an unknown kind");
        }
    }
    std::vector<const char *> patterns_c;
    for (const std::string & pattern : patterns) {
        patterns_c.push_back(pattern.c_str());
    }
    c.lazy = sp.grammar_lazy;
    if (c.lazy && patterns.empty() && tokens.empty()) {
        throw std::runtime_error("a grammar that waits for a trigger, and no trigger");
    }
    c.grmr = c.lazy ? llama_sampler_init_grammar_lazy_patterns(vocab, text.c_str(), "root", patterns_c.data(), patterns_c.size(),
                                                               tokens.data(), tokens.size())
                    : llama_sampler_init_grammar(vocab, text.c_str(), "root");
    if (c.grmr == nullptr) {
        throw request_error(400, "the grammar for this request could not be read");
    }

    // what the template has already written of the answer (the prompt's last part)
    std::vector<llama_token> prefill;
    if (!sp.generation_prompt.empty()) {
        const std::vector<llama_token> toks = common_tokenize(vocab, sp.generation_prompt, false, true);
        for (size_t i = 0; i < toks.size(); i++) {
            const std::string piece = common_token_to_piece(vocab, toks[i], true);
            if (i == 0 && !piece.empty() && std::isspace((unsigned char) piece[0]) &&
                    !std::isspace((unsigned char) sp.generation_prompt[0])) {
                continue;  // a space some tokenizers put before the first special token
            }
            prefill.push_back(toks[i]);
        }
    }
    if (!c.lazy && common_grammar_needs_prefill(sp.grammar)) {
        for (const llama_token t : prefill) {
            llama_sampler_accept(c.grmr, t);
        }
    }
    if (c.lazy && !chat.thinking_start_tag().empty() && !chat.thinking_end_tags().empty()) {
        const llama_tokens start = common_tokenize(vocab, chat.thinking_start_tag(), false, true);
        std::vector<llama_tokens> ends;
        for (const std::string & tag : chat.thinking_end_tags()) {
            if (!tag.empty()) {
                ends.push_back(common_tokenize(vocab, tag, false, true));
            }
        }
        if (!start.empty() && !ends.empty()) {
            c.rbudget = common_reasoning_budget_init(vocab, {start}, ends, ends.front(), INT_MAX);
            for (const llama_token t : prefill) {
                llama_sampler_accept(c.rbudget, t);
            }
        }
    }
}

sampling read_sampling(const json & body) {
    sampling s;
    const auto number = [&](const char * key, double def) {
        return body.contains(key) && body.at(key).is_number() ? body.at(key).get<double>() : def;
    };
    s.temperature = (float) number("temperature", s.temperature);
    s.top_p       = (float) number("top_p", s.top_p);
    s.top_k       = (int) number("top_k", s.top_k);
    if (body.contains("seed") && body.at("seed").is_number_integer()) {
        s.seed = (uint32_t) body.at("seed").get<int64_t>();
    }
    return s;
}

// Reads `prompt` (reusing what the pipeline still holds from the last request) and makes up to
// max_tokens tokens (below 0: as many as the context has room for). `on_text` gets the text made since
// its last call, never cut inside a character, with the tokens it came from; it returns false to stop.
// The end-of-turn token is not passed on. The answer ends before the first of `stops` that it would
// contain; text that may be the start of one waits until that is known. out.msg stays empty.
outcome run_tokens(engine & e, const std::vector<int32_t> & prompt, chooser & choose, int max_tokens,
                   const std::function<bool(const common_chat_input &)> & on_text, common_chat_input * rest = nullptr,
                   const std::vector<std::string> & stops = {}) {
    if (prompt.empty()) {
        throw request_error(400, "the prompt is empty");
    }
    if ((int) prompt.size() >= e.n_ctx) {
        throw request_error(400, "the prompt has " + std::to_string(prompt.size()) + " tokens, the context holds " +
                                 std::to_string(e.n_ctx));
    }
    const int room = e.n_ctx - (int) prompt.size();
    max_tokens = max_tokens < 0 ? room : std::min(max_tokens, room);

    outcome out;
    out.n_prompt = (int) prompt.size();

    // what the pipeline still holds from the last request; at least the last token is read again, for its logits
    size_t same = 0;
    while (same < e.read.size() && same < prompt.size() && e.read[same] == prompt[same]) {
        same++;
    }
    same = std::min(same, prompt.size() - 1);
    // (a model with recurrent layers goes back only to the end of the last prompt, or to the start)
    same = (size_t) e.pipe->can_rewind((int) same);
    out.n_cached = (int) same;

    e.busy_now++;
    struct leave {
        engine & e;
        ~leave() { e.busy_now--; }
    } leaving{e};
    const auto t0 = std::chrono::steady_clock::now();
    common_chat_input held;  // text not passed on yet: the end of it is inside a character, or may begin a stop text
    out.finish = "length";
    try {
        e.pipe->rewind((int) same);
        e.read.resize(same);
        // A model with recurrent layers (Qwen3.5) cannot go back to any position, only to one whose state
        // it kept. The next request of a chat repeats this prompt up to the last tokens (the template's
        // start of the answer, which an earlier answer is not always written with) and goes on differently
        // from there, so the state a few tokens before the prompt's end is the one kept.
        const size_t mark = e.pipe->recurrent() ? prompt.size() - std::min<size_t>(prompt.size(), 9) : prompt.size();
        if (mark > same && mark < prompt.size()) {
            e.compute.run([&] {
                return e.pipe->decode(std::vector<int32_t>(prompt.begin() + same, prompt.begin() + mark), e.chunk, false);
            });
            same = mark;
        }
        if (mark == same) {
            e.pipe->remember();
        }
        std::vector<float> logits = e.compute.run([&] {
            return e.pipe->decode(std::vector<int32_t>(prompt.begin() + same, prompt.end()), e.chunk, false);
        });
        e.read = prompt;
        out.prompt_s = seconds_since(t0);
        e.prompt_tokens += out.n_prompt - out.n_cached;
        e.prompt_us     += (int64_t) (out.prompt_s * 1e6);

        const auto t1 = std::chrono::steady_clock::now();
        const gpue::pipeline::token_times tt0 = e.pipe->token_time();
        for (int i = 0; i < max_tokens; i++) {
            const auto ts = std::chrono::steady_clock::now();
            const int32_t tok = choose.pick(logits);
            out.sample_s += seconds_since(ts);
            out.n_made++;
            if (llama_vocab_is_eog(e.vocab, tok)) {
                out.finish = "stop";
                break;
            }
            const std::string piece = common_token_to_piece(e.vocab, tok, true);
            held.append(piece, tok);
            if (incomplete_utf8_tail(held.text) == 0) {
                size_t cut = std::string::npos, wait = 0;
                for (const std::string & stop : stops) {
                    cut = std::min(cut, held.text.find(stop));
                    for (size_t len = std::min(stop.size() - 1, held.text.size()); len > wait; len--) {
                        if (held.text.compare(held.text.size() - len, len, stop, 0, len) == 0) {
                            wait = len;
                        }
                    }
                }
                const size_t pass = cut != std::string::npos ? cut : held.text.size() - wait;
                bool go_on = true;
                if (pass > 0) {
                    const auto tp = std::chrono::steady_clock::now();
                    go_on = on_text(held.substr(0, pass));
                    out.parse_s += seconds_since(tp);
                }
                held = cut != std::string::npos ? common_chat_input() : held.substr(pass);
                if (!go_on) {
                    out.finish = "cancelled";
                    break;
                }
                if (cut != std::string::npos) {
                    out.finish = "stop";
                    break;
                }
            }
            if (i + 1 == max_tokens) {
                break;  // nothing follows: the token need not be read
            }
            logits = e.compute.run([&] { return e.pipe->decode({tok}, 0, false); });
            e.read.push_back(tok);
        }
        out.made_s = seconds_since(t1);
        const gpue::pipeline::token_times tt1 = e.pipe->token_time();
        out.n_single = (int) (tt1.tokens - tt0.tokens);
        out.graph_s  = (double) (tt1.graph_ns - tt0.graph_ns) / 1e9;
        out.expert_s = (double) (tt1.expert_ns - tt0.expert_ns) / 1e9;
        out.before_s = (double) (tt1.before_ns - tt0.before_ns) / 1e9;
        e.made_tokens += out.n_made;
        e.made_us     += (int64_t) (out.made_s * 1e6);
    } catch (...) {
        e.pipe->rewind(0);
        e.read.clear();
        throw;
    }
    if (rest != nullptr) {
        *rest = held;
    } else if (!held.empty() && incomplete_utf8_tail(held.text) == 0 && out.finish != "cancelled") {
        on_text(held);  // (what waited for a stop text that did not come)
    }
    return out;
}

// The texts of "stop": the answer ends before the first of them.
std::vector<std::string> read_stops(const json & body) {
    std::vector<std::string> stops;
    if (!body.is_object() || !body.contains("stop") || body.at("stop").is_null()) {
        return stops;
    }
    const json & stop = body.at("stop");
    if (stop.is_string()) {
        stops.push_back(stop.get<std::string>());
    } else if (stop.is_array()) {
        for (const json & item : stop) {
            if (!item.is_string()) {
                throw request_error(400, "\"stop\" must be a text or a list of texts");
            }
            stops.push_back(item.get<std::string>());
        }
    } else {
        throw request_error(400, "\"stop\" must be a text or a list of texts");
    }
    stops.erase(std::remove(stops.begin(), stops.end(), std::string()), stops.end());
    return stops;
}

// The tokens of a chat prompt. The template's own text and what the request brought (messages, tool
// descriptions, the reasoning effort) are tokenized as one text, as llama-server does it: pieces that
// meet inside a line join into the tokens the model knows ("Reasoning: " and "low" give ": low", not
// ":", " ", "low"). Only when something the request brought spells a special token is the prompt
// tokenized part by part, so that it stays text there.
std::vector<int32_t> prompt_tokens(const llama_vocab * vocab, const common_chat_prompt & prompt) {
    bool spells_special = false;
    for (const common_chat_prompt_part & part : prompt.parts) {
        if (part.is_input && common_tokenize(vocab, part.text, false, true) != common_tokenize(vocab, part.text, false, false)) {
            spells_special = true;
            break;
        }
    }
    std::vector<llama_token> toks;
    if (!spells_special) {
        toks = common_tokenize(vocab, prompt.str(), true, true);
    } else {
        for (const common_chat_prompt_part & part : prompt.parts) {
            const std::vector<llama_token> more = common_tokenize(vocab, part.text, toks.empty(), !part.is_input);
            toks.insert(toks.end(), more.begin(), more.end());
        }
    }
    return std::vector<int32_t>(toks.begin(), toks.end());
}

std::string new_tool_call_id() {
    static const char letters[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    static std::mt19937_64 rng{std::random_device{}()};
    std::string id(32, '0');
    for (char & c : id) {
        c = letters[rng() % (sizeof(letters) - 1)];
    }
    return id;
}

// What a chat request asks of the template: the messages, the tools the model may call, the format the
// answer must have. Fields and defaults are llama-server's.
common_chat_templates_inputs read_chat(const engine & e, const json & body) {
    if (!body.is_object() || !body.contains("messages") || !body.at("messages").is_array()) {
        throw request_error(400, "the request needs a \"messages\" list");
    }
    const auto text = [&](const char * key, const std::string & def) {
        return body.contains(key) && body.at(key).is_string() ? body.at(key).get<std::string>() : def;
    };
    try {
        common_chat_templates_inputs in;
        in.messages         = common_chat_msgs_parse_oaicompat(body.at("messages"));
        in.use_jinja        = true;
        in.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
        if (body.contains("tools") && body.at("tools").is_array()) {
            in.tools = common_chat_tools_parse_oaicompat(body.at("tools"));
        }
        in.tool_choice = common_chat_tool_choice_parse_oaicompat(text("tool_choice", "auto"));
        const json caps = common_chat_templates_get_caps(e.tmpls.get());
        in.parallel_tool_calls = body.contains("parallel_tool_calls") && body.at("parallel_tool_calls").is_boolean()
                ? body.at("parallel_tool_calls").get<bool>()
                : caps.contains("supports_parallel_tool_calls") && caps.at("supports_parallel_tool_calls").is_boolean() &&
                  caps.at("supports_parallel_tool_calls").get<bool>();

        // the answer as JSON: "response_format" (OpenAI) or "json_schema" (llama-server)
        json schema = body.contains("json_schema") ? body.at("json_schema") : json();
        in.grammar  = text("grammar", "");
        if (!schema.is_null() && !in.grammar.empty()) {
            throw request_error(400, "a request can have \"json_schema\" or \"grammar\", not both");
        }
        if (body.contains("response_format") && body.at("response_format").is_object()) {
            const json & format = body.at("response_format");
            const std::string type = format.contains("type") && format.at("type").is_string() ? format.at("type").get<std::string>() : "";
            if (type == "json_object") {
                if (format.contains("schema") || schema.empty()) {
                    schema = format.contains("schema") ? format.at("schema") : json::object();
                }
            } else if (type == "json_schema") {
                if (format.contains("json_schema") && format.at("json_schema").is_object()) {
                    const json & wrapper = format.at("json_schema");
                    schema = wrapper.contains("schema") ? wrapper.at("schema") : json::object();
                } else {
                    schema = format.contains("schema") ? format.at("schema") : json::object();
                }
            } else if (!type.empty() && type != "text") {
                throw request_error(400, "\"response_format\" must be of type \"text\", \"json_object\" or \"json_schema\", not " + type);
            }
        }
        if (schema.is_object() && schema.empty()) {
            schema["type"] = "object";  // no schema given: any object
        }
        in.json_schema = schema.is_null() ? "" : schema.dump();
        if (!in.tools.empty() && in.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE && !in.grammar.empty()) {
            throw request_error(400, "a request with tools cannot have a \"grammar\" of its own");
        }

        if (body.contains("chat_template_kwargs") && body.at("chat_template_kwargs").is_object()) {
            for (const auto & item : body.at("chat_template_kwargs").items()) {
                in.chat_template_kwargs[item.key()] = item.value().dump();
            }
        }
        if (body.contains("reasoning_effort") && body.at("reasoning_effort").is_string()) {
            in.chat_template_kwargs["reasoning_effort"] = body.at("reasoning_effort").dump();
        }
        return in;
    } catch (const request_error &) {
        throw;
    } catch (const std::exception & err) {
        throw request_error(400, err.what());  // (a tool without a name, a message without a role, ...)
    }
}

// Runs one chat request. `on_msg` sees the message parsed so far after every piece of text; it returns
// false when the client has gone.
outcome run_chat(engine & e, const json & body, const std::function<bool(const common_chat_msg &)> & on_msg) {
    const common_chat_templates_inputs in = read_chat(e, body);
    const sampling s = read_sampling(body);
    const auto number = [&](const char * key, double def) {
        return body.contains(key) && body.at(key).is_number() ? body.at(key).get<double>() : def;
    };
    const int max_tokens = (int) number("max_completion_tokens", number("max_tokens", -1));
    const std::vector<std::string> stops = read_stops(body);

    std::unique_ptr<common_chat_session> made;
    try {
        made.reset(new common_chat_session(e.tmpls.get(), e.vocab, in));
    } catch (const std::exception & err) {
        throw request_error(400, err.what());  // (the template refuses the messages, a schema it cannot turn into a grammar)
    }
    common_chat_session & chat = *made;
    const std::vector<int32_t> prompt = prompt_tokens(e.vocab, chat.prompt());
    if (getenv("GPUE_SERVER_DEBUG") != nullptr) {
        fprintf(stderr, "gpue-server: the prompt, %zu tokens:\n%s\n", prompt.size(), chat.prompt().str().c_str());
    }
    chooser choose;
    choose.chain = make_sampler(s);
    if (getenv("GPUE_SERVER_TEST") != nullptr && body.contains("gpue_test_say") && body.at("gpue_test_say").is_string()) {
        choose.script     = common_tokenize(e.vocab, body.at("gpue_test_say").get<std::string>(), false, true);
        choose.script_end = llama_vocab_eos(e.vocab);
    }
    try {
        add_grammar(choose, e.vocab, chat, in);
    } catch (const request_error &) {
        throw;
    } catch (const std::exception & err) {
        throw request_error(400, std::string("the grammar for this request could not be set up: ") + err.what());
    }

    // a tool call keeps the id it was first shown with
    std::vector<std::string> call_ids;
    const auto with_ids = [&](common_chat_msg msg) {
        msg.set_tool_call_ids(call_ids, new_tool_call_id);
        return msg;
    };
    common_chat_input rest;
    const bool  show = getenv("GPUE_SERVER_DEBUG") != nullptr;
    std::string raw;
    outcome out = run_tokens(e, prompt, choose, max_tokens,
                             [&](const common_chat_input & text) {
                                 raw += text.text;
                                 return on_msg(with_ids(chat.feed(text)));
                             }, &rest, stops);
    try {
        out.msg = with_ids(chat.finish(rest));
    } catch (const std::exception & err) {
        // cut short, or not in the template's format: what was understood so far stands
        if (show) fprintf(stderr, "gpue-server: the end of the answer was not understood: %s\n", err.what());
        out.msg = with_ids(chat.msg());
        if (out.msg.content.empty() && out.msg.reasoning_content.empty() && out.msg.tool_calls.empty()) {
            // nothing of it is in the template's format (a grammar of the request that leaves no room for
            // it): the text as it is
            out.msg.role    = "assistant";
            out.msg.content = raw + rest.text;
        }
    }
    if (show) fprintf(stderr, "gpue-server: the answer as the model wrote it:\n%s\n", raw.c_str());
    if (out.finish == "stop" && !out.msg.tool_calls.empty()) {
        out.finish = "tool_calls";
    }
    return out;
}

json usage_json(const outcome & o) {
    return json{{"prompt_tokens", o.n_prompt}, {"completion_tokens", o.n_made}, {"total_tokens", o.n_prompt + o.n_made}};
}

json timings_json(const outcome & o) {
    const int read = o.n_prompt - o.n_cached;
    return json{
        {"cache_n", o.n_cached},
        {"prompt_n", read},
        {"prompt_ms", o.prompt_s * 1e3},
        {"prompt_per_second", o.prompt_s > 0 ? read / o.prompt_s : 0.0},
        {"predicted_n", o.n_made},
        {"predicted_ms", o.made_s * 1e3},
        {"predicted_per_second", o.made_s > 0 ? o.n_made / o.made_s : 0.0},
        {"sample_ms", o.sample_s * 1e3},
        {"parse_ms", o.parse_s * 1e3},
        // per generated token, in milliseconds: the token's whole graph, of that the experts in RAM (0 unless
        // GPUE_SPLIT has groups of processors compute them), and the work before the graph
        {"gpue_token_n", o.n_single},
        {"gpue_token_graph_ms", o.n_single > 0 ? o.graph_s * 1e3 / o.n_single : 0.0},
        {"gpue_token_experts_ms", o.n_single > 0 ? o.expert_s * 1e3 / o.n_single : 0.0},
        {"gpue_token_before_ms", o.n_single > 0 ? o.before_s * 1e3 / o.n_single : 0.0},
    };
}

std::string new_id() {
    static std::atomic<uint64_t> n{0};
    return "chatcmpl-gpue-" + std::to_string((uint64_t) std::time(nullptr)) + "-" + std::to_string(++n);
}

httplib::Server * g_server = nullptr;

void on_signal(int) {
    if (g_server != nullptr) {
        g_server->stop();  // listen returns, and main frees what it holds
    }
}

}  // namespace

int main(int argc, char ** argv) {
    std::string path, vocab_path, template_path, devices_arg, layers_arg, host_experts_arg, host = "127.0.0.1", alias;
    int gen_threads = 0;
    int port = 8080, n_threads = 4, n_ctx = 8192, chunk = 4096, ring = 0, min_batch = 600, gen_device = -1;
    int block_first = 0;  // --block-first K: with --alternate, the first K devices keep their runs of layers
    bool flash = false, in_ram = false, alternate = false, op_offload = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const auto next = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s needs a value\n", a.c_str());
                exit(2);
            }
            return argv[++i];
        };
        if (a == "-m" || a == "--model") path = next();
        else if (a == "--metrics") {}  // always on
        else if (a == "--host") host = next();
        else if (a == "--port") port = atoi(next());
        else if (a == "--threads" || a == "-t") n_threads = atoi(next());
        else if (a == "--gen-threads") gen_threads = atoi(next());
        else if (a == "--ctx" || a == "-c") n_ctx = atoi(next());
        else if (a == "--chunk") chunk = atoi(next());
        else if (a == "--flash") flash = true;
        else if (a == "--devices") devices_arg = next();
        else if (a == "--layers") layers_arg = next();
        else if (a == "--host-experts") host_experts_arg = next();
        else if (a == "--op-offload") op_offload = true;
        else if (a == "--ring") ring = atoi(next());
        else if (a == "--min-batch") min_batch = atoi(next());
        else if (a == "--ram") in_ram = true;
        else if (a == "--alternate") alternate = true;
        else if (a == "--features") {
            // what this build can do, for the launcher (`up --engine auto`): one line of words
            // (count: /props, /apply-template and /tokenize, which the handoff proxy needs; qwen3: reads the
            // qwen3 and qwen3moe architectures beside gpt-oss; qwen35: and qwen35 and qwen35moe)
            printf("gpue-server features: park gen-threads count qwen3 qwen35"
#ifdef GGML_USE_RPC
                   " rpc"
#endif
                   "\n");
            return 0;
        }
        else if (a == "--block-first") block_first = atoi(next());
        else if (a == "--gen-device") gen_device = atoi(next());
        else if (a == "--vocab") vocab_path = next();
        else if (a == "--chat-template-file") template_path = next();
        else if (a == "--alias" || a == "-a") alias = next();
        else if (path.empty() && a.rfind("--", 0) != 0) path = a;
        else {
            fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (path.empty() || n_ctx <= 1) {
        fprintf(stderr, "usage: gpue-server model.gguf [--host H] [--port P] [--ctx N] [--chunk N] [--threads T] [--flash]\n"
                        "       (as llama-server: -m model.gguf, -c N, -t T, -a name)\n"
                        "       [--devices CUDA1,CUDA0 --layers 18,19 [--alternate] [--host-experts 0-30] [--op-offload]]\n"
                        "       [--ring N [--min-batch M]] [--ram]   (the placement arguments mean what they mean in gpue-compare)\n"
                        "       [--gen-device D]   (generated tokens compute their attention on device D alone)\n"
                        "       [--gen-threads N]  (CPU threads for a generated token; prompts use --threads)\n"
                        "       [--vocab other.gguf] [--chat-template-file t.jinja]   (tokenizer and template from elsewhere)\n"
                        "       [--alias name]   (the model name the server reports)\n");
        return 2;
    }

    try {
        engine e;
        e.n_ctx = n_ctx;
        e.chunk = chunk;
        e.name  = alias.empty() ? path.substr(path.find_last_of("/\\") + 1) : alias;
        gpue::load_model(path, e.m);
        const int n_layer = e.m.hp.n_layer;

        llama_backend_init();
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level >= GGML_LOG_LEVEL_ERROR) {
                fputs(text, stderr);
            }
        }, nullptr);

        if (!devices_arg.empty()) {
            gpue::placement pl;
            pl.layer_device.assign(n_layer + 1, -1);
            pl.experts_on_host.assign(n_layer, false);
            for (const std::string & name : pieces(devices_arg, ',')) {
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
#ifdef GGML_USE_RPC
                // (an experiment) rpc:HOST:PORT is the first device of a llama.cpp rpc-server on another PC
                if (dev == nullptr && name.rfind("rpc:", 0) == 0) {
                    ggml_backend_reg_t reg = ggml_backend_rpc_add_server(name.c_str() + 4);
                    dev = reg != nullptr && ggml_backend_reg_dev_count(reg) > 0 ? ggml_backend_reg_dev_get(reg, 0) : nullptr;
                }
#endif
                if (dev == nullptr) {
                    fprintf(stderr, "no device named %s; there are:", name.c_str());
                    for (size_t d = 0; d < ggml_backend_dev_count(); d++) {
                        fprintf(stderr, " %s", ggml_backend_dev_name(ggml_backend_dev_get(d)));
                    }
                    fprintf(stderr, "\n");
                    return 2;
                }
                e.backends.push_back(ggml_backend_dev_init(dev, nullptr));
            }
            std::vector<int> counts;
            int total = 0;
            for (const std::string & count : pieces(layers_arg, ',')) {
                counts.push_back(atoi(count.c_str()));
                total += counts.back();
            }
            if (counts.size() != e.backends.size()) {
                fprintf(stderr, "--layers needs one count for each device\n");
                return 2;
            }
            if (total > n_layer + 1) {
                fprintf(stderr, "--layers: the model has %d layers and the output\n", n_layer);
                return 2;
            }
            int at = n_layer + 1 - total;
            for (size_t d = 0; d < counts.size(); d++) {
                for (int k = 0; k < counts[d]; k++) {
                    pl.layer_device[at++] = (int) d;
                }
            }
            if (alternate) {
                // (--block-first K: the first K devices keep their runs, for a card on another PC, which
                // holds its experts and should be entered once per chunk; the others take turns after them)
                const int n_block = std::max(0, std::min(block_first, (int) e.backends.size() - 1));
                int from = n_layer + 1 - total;
                for (int d = 0; d < n_block; d++) {
                    from += counts[d];
                }
                int turn = 0;
                for (int il = from; il < n_layer; il++) {
                    pl.layer_device[il] = n_block + turn++ % ((int) e.backends.size() - n_block);
                }
                pl.layer_device[n_layer] = pl.layer_device[n_layer - 1];
            }
            for (const std::string & range : pieces(host_experts_arg, ',')) {
                const size_t dash = range.find('-');
                const int lo = atoi(range.c_str());
                const int hi = dash == std::string::npos ? lo : atoi(range.c_str() + dash + 1);
                for (int il = lo; il <= hi && il < n_layer; il++) {
                    pl.experts_on_host[il] = true;
                }
            }
            gpue::place_model(e.m, e.backends, pl);
        }

        // the pipeline first: it takes its page-locked memory while RAM is still free
        e.pipe = std::make_unique<gpue::pipeline>(e.m, n_ctx, n_threads, e.backends, op_offload, ring, min_batch, flash);
        e.pipe->set_gen_threads(gen_threads);
        if (in_ram) {
            const auto t0 = std::chrono::steady_clock::now();
            gpue::load_into_ram(e.m);
            printf("read into RAM in %.1f s\n", seconds_since(t0));
        }
        e.pipe->set_flash(flash);
        if (gen_device < 0 && getenv("GPUE_GEN_DEVICE") != nullptr) {
            gen_device = atoi(getenv("GPUE_GEN_DEVICE"));  // (to try it through `up`, which does not pass the argument yet)
        }
        if (gen_device >= 0) {
            // before the first prompt: if the device has no room for this, it shows now and not in a chat
            const bool ok = e.pipe->generate_on(gen_device);
            printf("generation on device %d: %s\n", gen_device, ok ? "set up" : "not possible, placement unchanged");
        }

        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        e.vocab_model = llama_model_load_from_file((vocab_path.empty() ? path : vocab_path).c_str(), mp);
        if (e.vocab_model == nullptr) {
            fprintf(stderr, "cannot read the tokenizer of %s\n", (vocab_path.empty() ? path : vocab_path).c_str());
            return 1;
        }
        e.vocab = llama_model_get_vocab(e.vocab_model);
        if (llama_vocab_n_tokens(e.vocab) != e.m.hp.n_vocab) {
            fprintf(stderr, "the tokenizer has %d tokens, the model %d\n", llama_vocab_n_tokens(e.vocab), e.m.hp.n_vocab);
            return 1;
        }
        std::string tmpl_text;
        if (!template_path.empty()) {
            std::ifstream f(template_path, std::ios::binary);
            if (!f) {
                fprintf(stderr, "cannot read %s\n", template_path.c_str());
                return 1;
            }
            std::stringstream ss;
            ss << f.rdbuf();
            tmpl_text = ss.str();
        }
        e.tmpls = common_chat_templates_init(e.vocab_model, tmpl_text);

        httplib::Server srv;
        srv.set_read_timeout(600);
        srv.set_write_timeout(600);
        const auto send = [](httplib::Response & res, int status, const json & j) {
            res.status = status;
            res.set_content(j.dump_safe(), "application/json; charset=utf-8");
        };
        srv.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
            send(res, 200, json{{"status", "ok"}});
        });
        srv.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
            json list = json::array();
            list.push_back({{"id", e.name}, {"object", "model"}, {"owned_by", "gpuensemble"}});
            send(res, 200, json{{"object", "list"}, {"data", list}});
        });
        srv.Get("/metrics", [&](const httplib::Request &, httplib::Response & res) {
            char text[512];
            snprintf(text, sizeof(text),
                     "llamacpp:prompt_tokens_total %lld\n"
                     "llamacpp:prompt_seconds_total %.3f\n"
                     "llamacpp:tokens_predicted_total %lld\n"
                     "llamacpp:tokens_predicted_seconds_total %.3f\n"
                     "llamacpp:requests_processing %d\n",
                     (long long) e.prompt_tokens.load(), e.prompt_us.load() / 1e6,
                     (long long) e.made_tokens.load(), e.made_us.load() / 1e6, e.busy_now.load());
            res.set_content(text, "text/plain; version=0.0.4; charset=utf-8");
        });
        // llama-server's /props, /apply-template and /tokenize, as far as GPUEnsemble's handoff proxy uses them: it
        // counts the tokens of a chat before it sends it, to summarize the older part of one that has grown too long.
        // They read the template and the vocabulary only, so they do not wait for a request that is being answered.
        srv.Get("/props", [&](const httplib::Request &, httplib::Response & res) {
            send(res, 200, json{{"default_generation_settings", {{"n_ctx", e.n_ctx}}}, {"total_slots", 1},
                                {"model_alias", e.name}, {"engine", "gpuensemble"}});
        });
        srv.Post("/apply-template", [&](const httplib::Request & req, httplib::Response & res) {
            const json body = json::parse_no_throw(req.body);
            if (body.is_discarded() || !body.is_object() || !body.contains("messages")) {
                send(res, 400, error_json("the request needs \"messages\"", "invalid_request_error"));
                return;
            }
            try {
                const common_chat_templates_inputs in = read_chat(e, body);
                std::unique_ptr<common_chat_session> made;
                try {
                    made.reset(new common_chat_session(e.tmpls.get(), e.vocab, in));
                } catch (const std::exception & err) {
                    throw request_error(400, err.what());
                }
                send(res, 200, json{{"prompt", made->prompt().str()}});
            } catch (const request_error & err) {
                send(res, err.status, error_json(err.what(), "invalid_request_error"));
            } catch (const std::exception & err) {
                send(res, 500, error_json(err.what(), "server_error"));
            }
        });
        srv.Post("/tokenize", [&](const httplib::Request & req, httplib::Response & res) {
            const json body = json::parse_no_throw(req.body);
            if (body.is_discarded() || !body.is_object() || !body.contains("content") || !body.at("content").is_string()) {
                send(res, 400, error_json("the request needs a \"content\" text", "invalid_request_error"));
                return;
            }
            const auto flag = [&](const char * key, bool def) {
                return body.contains(key) && body.at(key).is_boolean() ? body.at(key).get<bool>() : def;
            };
            try {
                const std::vector<llama_token> toks = common_tokenize(e.vocab, body.at("content").get<std::string>(),
                                                                      flag("add_special", false), flag("parse_special", true));
                send(res, 200, json{{"tokens", toks}});
            } catch (const std::exception & err) {
                send(res, 500, error_json(err.what(), "server_error"));
            }
        });
        // llama-server's own plain completion, as far as GPUEnsemble's launcher uses it (the warm-up)
        srv.Post("/completion", [&](const httplib::Request & req, httplib::Response & res) {
            const json body = json::parse_no_throw(req.body);
            if (body.is_discarded() || !body.is_object() || !body.contains("prompt") || !body.at("prompt").is_string()) {
                send(res, 400, error_json("the request needs a \"prompt\" text", "invalid_request_error"));
                return;
            }
            try {
                std::lock_guard<std::mutex> turn(e.busy);
                const std::vector<llama_token> toks = common_tokenize(e.vocab, body.at("prompt").get<std::string>(), true, true);
                const int n = body.contains("n_predict") && body.at("n_predict").is_number() ? (int) body.at("n_predict").get<double>() : -1;
                std::string text;
                chooser choose;
                choose.chain = make_sampler(read_sampling(body));
                const outcome o = run_tokens(e, std::vector<int32_t>(toks.begin(), toks.end()), choose, n,
                                             [&](const common_chat_input & made) { text += made.text; return true; });
                json out = {{"content", text}, {"tokens_predicted", o.n_made}, {"tokens_evaluated", o.n_prompt},
                            {"stop", true}, {"model", e.name}};
                out["timings"] = timings_json(o);
                send(res, 200, out);
            } catch (const request_error & err) {
                send(res, err.status, error_json(err.what(), "invalid_request_error"));
            } catch (const std::exception & err) {
                send(res, 500, error_json(err.what(), "server_error"));
            }
        });
        srv.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
            const json body = json::parse_no_throw(req.body);
            if (body.is_discarded()) {
                send(res, 400, error_json("the request body is not JSON", "invalid_request_error"));
                return;
            }
            const bool stream = body.is_object() && body.contains("stream") && body.at("stream").is_boolean() &&
                                body.at("stream").get<bool>();
            const std::string id      = new_id();
            const int64_t     created = (int64_t) std::time(nullptr);
            if (!stream) {
                try {
                    std::lock_guard<std::mutex> turn(e.busy);
                    const outcome o = run_chat(e, body, [](const common_chat_msg &) { return true; });
                    json choice = {{"index", 0}, {"finish_reason", o.finish}};
                    choice["message"] = o.msg.to_json_oaicompat();
                    json choices = json::array();
                    choices.push_back(choice);
                    json out = {{"id", id}, {"object", "chat.completion"}, {"created", created}, {"model", e.name}};
                    out["choices"] = choices;
                    out["usage"]   = usage_json(o);
                    out["timings"] = timings_json(o);
                    send(res, 200, out);
                } catch (const request_error & err) {
                    send(res, err.status, error_json(err.what(), "invalid_request_error"));
                } catch (const std::exception & err) {
                    send(res, 500, error_json(err.what(), "server_error"));
                }
                return;
            }
            try {
                read_chat(e, body);  // a request that cannot be read is refused before the stream opens
                read_stops(body);
            } catch (const request_error & err) {
                send(res, err.status, error_json(err.what(), "invalid_request_error"));
                return;
            }
            res.set_header("Cache-Control", "no-cache");
            res.set_chunked_content_provider("text/event-stream", [&e, body, id, created](size_t, httplib::DataSink & sink) {
                const auto event = [&](const json & delta, const json & finish, const outcome * o) {
                    json choice = {{"index", 0}};
                    choice["delta"]         = delta;
                    choice["finish_reason"] = finish;
                    json choices = json::array();
                    choices.push_back(choice);
                    json out = {{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", e.name}};
                    out["choices"] = choices;
                    if (o != nullptr) {
                        out["usage"]   = usage_json(*o);
                        out["timings"] = timings_json(*o);
                    }
                    const std::string line = "data: " + out.dump_safe() + "\n\n";
                    return sink.write(line.data(), line.size());
                };
                const auto fail = [&](const std::string & message, const char * type) {
                    const std::string line = "data: " + error_json(message, type).dump_safe() + "\n\n";
                    sink.write(line.data(), line.size());
                };
                try {
                    std::lock_guard<std::mutex> turn(e.busy);
                    common_chat_msg shown;
                    shown.role = "assistant";
                    bool open  = event(json{{"role", "assistant"}}, json(nullptr), nullptr);
                    // A tool call is announced once, with its id and name, when its arguments begin (or at
                    // the end, if it has none); after that only the new part of the arguments is sent.
                    std::set<size_t> announced;
                    const auto call_event = [&](size_t index, const std::string & call_id, const std::string & name,
                                                const std::string & arguments) {
                        json call = {{"index", index}};
                        if (!call_id.empty()) {
                            call["id"]   = call_id;
                            call["type"] = "function";
                        }
                        json function = json::object();
                        if (!name.empty())      function["name"]      = name;
                        if (!arguments.empty()) function["arguments"] = arguments;
                        if (!function.empty()) {
                            call["function"] = function;
                        }
                        json calls = json::array();
                        calls.push_back(call);
                        open = open && event(json{{"tool_calls", calls}}, json(nullptr), nullptr);
                    };
                    const auto show_msg = [&](const common_chat_msg & msg, bool last) {
                        for (const common_chat_msg_diff & d : common_chat_msg_diff::compute_diffs(shown, msg)) {
                            json delta = json::object();
                            if (!d.reasoning_content_delta.empty()) {
                                delta["reasoning_content"] = d.reasoning_content_delta;
                            }
                            if (!d.content_delta.empty()) {
                                delta["content"] = d.content_delta;
                            }
                            if (!delta.empty()) {
                                open = open && event(delta, json(nullptr), nullptr);
                            }
                            const size_t i = d.tool_call_index;
                            if (i != std::string::npos && i < msg.tool_calls.size() && !d.tool_call_delta.arguments.empty()) {
                                const bool first = announced.insert(i).second;
                                call_event(i, first ? msg.tool_calls[i].id : "", first ? msg.tool_calls[i].name : "",
                                           d.tool_call_delta.arguments);
                            }
                        }
                        if (last) {
                            for (size_t i = 0; i < msg.tool_calls.size(); i++) {
                                if (!msg.tool_calls[i].name.empty() && announced.insert(i).second) {
                                    call_event(i, msg.tool_calls[i].id, msg.tool_calls[i].name, "");
                                }
                            }
                        }
                        shown = msg;
                        return open;
                    };
                    const outcome o = run_chat(e, body, [&](const common_chat_msg & msg) { return show_msg(msg, false); });
                    show_msg(o.msg, true);
                    if (open) {
                        event(json::object(), json(o.finish), &o);
                    }
                } catch (const request_error & err) {
                    fail(err.what(), "invalid_request_error");
                } catch (const std::exception & err) {
                    fail(err.what(), "server_error");
                }
                const std::string done = "data: [DONE]\n\n";
                sink.write(done.data(), done.size());
                sink.done();
                return true;
            });
        });

        if (!srv.bind_to_port(host, port)) {
            fprintf(stderr, "cannot listen on %s:%d\n", host.c_str(), port);
            return 1;
        }
        printf("gpue-server: %s, context %d, listening on http://%s:%d\n", e.name.c_str(), n_ctx, host.c_str(), port);
        fflush(stdout);
        g_server = &srv;
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        srv.listen_after_bind();
        g_server = nullptr;
        printf("gpue-server: stopping\n");
        fflush(stdout);

        e.pipe.reset();
        llama_model_free(e.vocab_model);
    } catch (const std::exception & err) {
        fprintf(stderr, "error: %s\n", err.what());
        return 1;
    }
    return 0;
}
