# Time to the first token on short questions (E5, 2026-11-26)

Qwen3.8-Flash-Next GSQ-RCO IQ3_XXS on the E5 alone (2x Xeon E5-2680 v1, 64 GB, RTX 2080 Ti + RTX 2080
SUPER), llama.cpp b12375 CUDA, `up` with the planner's placement (Ti 0-33, SUPER 34-47, 31.4 GiB in RAM),
cards held at full clocks. Questions sent to `/v1/chat/completions` with `stream: true`, each as a new
conversation ("日本の首都は?" and four like it); times from sending to the first streamed token.

## Where the 5 s went

| case | tokens read (cached) | first token | first word of the answer |
|---|---|---|---|
| no prompt cache | 56 (0) | 3.7-4.4 s | |
| system prompt in the cache | 14-16 (42) | 1.5-2.3 s | 8-15 s |
| the same conversation again | 4 | 0.81 s | |
| `enable_thinking: false` | 16 (0) | | 1.1-1.4 s |

- The model's chat template adds a 42-token system prompt to every conversation
  ("Reasoning effort is set to xhigh. ..."), so a one-line question is 56 tokens. Short prompts are
  read on the CPU at 7-15 tokens/s on this PC (benchmarks/cpu-expert-types.md), so reading the
  system prompt took most of the ~5 s.
- The first question after `up` was ready took 16 s: the warm-up's prompts ("hello hello ...") had not
  read the template's start.
- After the first token, the model reasons for 45-87 tokens at 6-10 tokens/s before the answer.

## What `up` does now

The warm-up ends with one chat message (`max_tokens` 1, `cache_prompt` true), so the template's start is in
the prompt cache when the first question comes.

| | first question after ready | questions 2-5 |
|---|---|---|
| before (first question 53 tokens) | 16 s to the first token | |
| after (14 tokens read, 42 cached) | 1.79 s | 1.25-1.52 s |

The warm-up took 40 s instead of 48 (the run before also had a cold page cache); the chat message took 4.8 s
of it.

## Reasoning effort

`/props` lists `reasoning_effort_levels` ["low", "medium", "xhigh"]. The llama.cpp web page shows them
in the bulb menu next to the input (Default / Off / Low / Medium / Extra High). Five short questions,
averages, all answered correctly:

| `reasoning_effort` | first word of the answer | reasoning tokens |
|---|---|---|
| (default, xhigh) | 9.1 s | 64 |
| none | 1.3 s | 0 |
| low | 7.2 s | 49 |
| medium | 6.8 s | 53 |

Two harder questions (`max_tokens` 1024):

| question | default | low | none |
|---|---|---|---|
| 1234 x 5678 by long multiplication | no answer (1024 tokens of reasoning) | right working, cut at the last line, answer from 74 s | 1.6 s, wrong (7,006,052) |
| apples and oranges, price of 7 + 8 | right, 32.6 s | right, 15.5 s | right, 3.3 s |

- `none` answers short questions in about a second; it got the long multiplication wrong.
- `low` and `medium` keep about 80% of the reasoning on short questions. `low` has its own system
  prompt, which the warm-up does not cache: its first question read 44 tokens (3.3 s).
- `/no_think` at the end of a question does not stop this model's reasoning (62-124 tokens).
