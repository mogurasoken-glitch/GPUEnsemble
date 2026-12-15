"""Faster generating with the model's own MTP head (multi-token prediction).

Some models come with a small extra block that guesses the next few tokens
(Qwen3.8-Flash-Next: one layer, 4 GB at Q8_0). llama.cpp lets that head
draft 2-3 tokens and has the full model check all of them in one pass
(``--spec-type draft-mtp``). The answer stays the same token for token; a
token costs fewer passes through the model.

That pays off most where each pass waits on something other than the
cards' arithmetic, such as other PCs over the network. Measured on three
PCs (Flash-Next UD-Q4_K_XL over the E5's two cards, the 4090 PC's card and
the laptop's CPU, llama.cpp b12375, 2026-12-04, draft 3 tokens):
short answers 5.5 -> 9.3 tokens/s, after a 569-token prompt 3.4 -> 5.1,
300 tokens of thinking 3.7 -> 4.4. Reading prompts was as fast as before.

The head is a separate file next to the model on Hugging Face
(``hub.pull_mtp``). Its routed experts stay in RAM and run on the CPU
(``-otd``): drafting reads only the experts the guess picks, and they would
take the space the model's own layers need on the card. The rest of the
head (attention, output) goes on one of this PC's cards.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .devices import Device, Host
from .gguf import GGUFFile, read_gguf
from .model import ModelProfile
from .plan import SEQUENCES, Plan

# Tokens the head drafts before the model checks them: 3 was a little faster than 2 on every prompt kind
# measured (see the module text); more rarely pays off since the head's guesses get worse further out.
DRAFT_TOKENS = 3
# The draft's own compute buffers and KV cache on its card, beyond its weights there: the 1.0 GB the card
# lost when the head was added (2026-12-04) less the 0.76 GB of head weights it holds.
DRAFT_BUFFER_BYTES = 384 * 1024**2
# Draft experts kept off the cards (llama.cpp -otd), as a tensor-name pattern.
EXPERTS_ON_CPU = "ffn_.*_exps=CPU"
# Models whose recurrent layers llama.cpp can take back by a few tokens (llm_arch_supports_rs_rollback in
# b12375). While drafting it keeps, for each sequence, one more copy of every recurrent layer's state for
# each drafted token (n_rs_seq = --spec-draft-n-max), on the card that holds the layer, so that a guess
# the model rejects can be undone. Qwen3.8-Flash-Next on the E5 + the RTX 4090 PC, 2026-12-14: a plan that
# counted one state per sequence put 23 layers on the 2080 SUPER with the display (6.6 of 6.7 GiB), and
# llama-server ran out of the card's memory allocating its cache (17 recurrent layers x 3.1 MiB x 4
# sequences x 3 copies = 0.6 GiB it did not count).
ROLLBACK_ARCHITECTURES = frozenset({
    "kimi-k3", "kimi-k31", "qwen35", "qwen35moe", "clover_moe", "qwen4exp", "deepseek4", "deepseek41",
    "glm5-next", "nemotron_h", "nemotron_h_moe", "lfm2", "lfm2moe", "lfm3", "bailingmoe3"})


def keeps_draft_states(model: ModelProfile) -> bool:
    """Whether drafting makes llama.cpp keep extra copies of this model's recurrent states."""
    return model.architecture in ROLLBACK_ARCHITECTURES and any(lp.state_bytes for lp in model.layers)


def with_draft_states(model: ModelProfile, draft_tokens: int = DRAFT_TOKENS) -> ModelProfile:
    """``model`` for a plan made for drafting: each recurrent layer's state counted ``1 + draft_tokens`` times."""
    if not keeps_draft_states(model):
        return model
    return replace(model, layers=[replace(lp, state_bytes=lp.state_bytes * (1 + draft_tokens)) for lp in model.layers])


def draft_state_bytes(model: ModelProfile, first: int = 0, last: int | None = None,
                      draft_tokens: int = DRAFT_TOKENS) -> int:
    """Bytes the extra state copies of layers ``first``..``last`` (inclusive; all when None) take."""
    if not keeps_draft_states(model):
        return 0
    layers = model.layers[first:(len(model.layers) if last is None else last + 1)]
    return sum(lp.state_bytes for lp in layers) * SEQUENCES * draft_tokens


def short_of_draft_states(plan: Plan, model: ModelProfile, draft_tokens: int = DRAFT_TOKENS) -> list[str]:
    """The devices of a plan made without drafting that have no room for the state copies drafting adds."""
    return [s.device for s in plan.stages if s.n_layers
            and draft_state_bytes(model, s.first_layer, s.last_layer, draft_tokens) > s.capacity_bytes - s.used_bytes]


@dataclass
class MtpHead:
    path: str
    card_bytes: int  # weights that go on the draft's card, its buffers included
    ram_bytes: int  # weights that stay in RAM: the routed experts and the token table


def _is_expert(name: str) -> bool:
    return "_exps" in name


def _is_ram_table(name: str) -> bool:
    # llama.cpp keeps a model's input token table in RAM (its rows are picked, not multiplied)
    return name.startswith("token_embd")


def head_from(g: GGUFFile, path: str | None = None) -> MtpHead:
    """Where a head's weights will be, read from its GGUF header."""
    card = ram = 0
    for t in g.tensors:
        size = t.size if t.size is not None else t.nbytes
        if _is_expert(t.name) or _is_ram_table(t.name):
            ram += size
        else:
            card += size
    return MtpHead(path or g.path, card + DRAFT_BUFFER_BYTES, ram)


def read_head(path: str) -> MtpHead:
    """Check that ``path`` is an MTP head (it has an ``nextn`` block) and say where its weights go."""
    g = read_gguf(path)
    if not mtp_layers(g):
        raise ValueError(f"{path} is not an MTP head: it has no nextn block")
    return head_from(g, path)


def mtp_layers(g: GGUFFile) -> int:
    """How many MTP blocks a GGUF file holds: its ``nextn_predict_layers``, when it also has their tensors.
    A model file with them built in needs no separate head (``-md``), only ``--spec-type draft-mtp``."""
    n = g.arch_key("nextn_predict_layers", 0) or 0
    if not n or not any(".nextn." in t.name for t in g.tensors):
        return 0
    return int(n)


def draft_card(plan: Plan, devices: list[Device], head: MtpHead) -> Device | None:
    """The card of this PC that takes the head's attention and output: the one the plan leaves the most
    room on, if that room holds them; None puts the whole head on the CPU."""
    by_name = {d.name: d for d in devices}
    best, room = None, 0
    for s in plan.stages:
        dev = by_name.get(s.device)
        if dev is None or dev.is_remote or not dev.llama_device:
            continue
        free = s.capacity_bytes - s.used_bytes
        if free > room:
            best, room = dev, free
    return best if best is not None and room >= head.card_bytes else None


def reserve(devices: list[Device], host: Host, head: MtpHead) -> tuple[list[Device], Host, Device | None]:
    """``devices`` and ``host`` with the head's share kept free, and the card that takes its attention and
    output (None: the whole head in RAM), for a plan made after the head is known (Fortissimo mode).

    ``draft_card`` picks the card from the room a finished plan leaves. A model that fills every card
    leaves none, so here the room is taken first: on this PC's card with the most of it, and in its RAM.
    """
    mine = [d for d in devices if not d.is_remote and d.llama_device and d.usable_bytes >= head.card_bytes]
    card = max(mine, key=lambda d: d.usable_bytes, default=None)
    kept = [replace(d, reserve_bytes=d.reserve_bytes + head.card_bytes) if d is card else d for d in devices]
    if card is not None:
        card = kept[devices.index(card)]
    return kept, replace(host, ram_bytes=max(0, host.ram_bytes - ram_needed(head, card))), card


def ram_needed(head: MtpHead, card: Device | None) -> int:
    """RAM the head takes on this PC: its experts and token table, and the rest too without a card."""
    return head.ram_bytes + (0 if card else head.card_bytes - DRAFT_BUFFER_BYTES)


def fits_in_ram(plan: Plan, host: Host, head: MtpHead, card: Device | None) -> bool:
    """Whether the RAM the plan leaves free on this PC holds the head too."""
    return plan.cpu_bytes + ram_needed(head, card) <= host.ram_bytes


def draft_args(head_path: str | None, card: Device | None, draft_tokens: int = DRAFT_TOKENS) -> list[str]:
    """llama-server arguments that turn MTP drafting on.

    ``head_path`` is the separate head (``-md``); None when the model file has its MTP block built in.
    ``card`` is the card for the head's attention and output (None: all on the CPU).
    """
    args = []
    if head_path:
        args += ["-md", head_path]
    args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(draft_tokens)]
    if card is not None:
        args += ["-devd", card.llama_device or "", "-ngld", "99", "-otd", EXPERTS_ON_CPU]
    else:
        args += ["-ngld", "0"]
    return args
