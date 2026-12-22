"""Long conversations through the router, live: every turn sees the whole conversation so far, including the
answers the other side wrote, so switching sides mid-conversation and the judge seeing only the newest turn are
both tested.

    python longchat.py run --server http://127.0.0.1:8090 --label routed --mode separate
    python longchat.py run --server http://127.0.0.1:8091 --label small  --mode separate
    python longchat.py run --server http://127.0.0.1:8092 --label large  --mode separate
    python longchat.py run --server http://127.0.0.1:8090 --label routed-m --mode marathon
    python longchat.py report routed small large
    python longchat.py proxy --small http://127.0.0.1:8091 --large http://127.0.0.1:8092   (the router alone,
        from this checkout's route.py, for a PC without the whole planner installed)

--mode separate runs the 8 conversations one by one (5-6 turns each); marathon runs all 42 turns as one
conversation, topics one after another, so the context grows to tens of thousands of characters and the
recall questions ask about turns far back. Through the router, which side answered is read from the reply's
X-GPUEnsemble-Route header. Turns of kind "free" (chit-chat) are not scored. Results go to results/.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval import correct, final_answer, think_kwargs  # noqa: E402

RESULTS = HERE / "results"


def load() -> dict:
    return json.loads((HERE / "conversations.json").read_text(encoding="utf-8"))


def chat(server: str, body: dict, timeout: float = 3600) -> tuple[dict, str | None]:
    req = urllib.request.Request(server.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode("utf-8"),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8")), r.headers.get("X-GPUEnsemble-Route")


def sessions(data: dict, mode: str) -> list[tuple[str, list[dict]]]:
    convs = data["conversations"]
    if mode == "marathon":
        return [("marathon", [dict(t, conv=c["id"]) for c in convs for t in c["turns"]])]
    return [(c["id"], [dict(t, conv=c["id"]) for t in c["turns"]]) for c in convs]


def cmd_run(a) -> int:
    RESULTS.mkdir(exist_ok=True)
    data = load()
    out = RESULTS / f"long-{a.label}.jsonl"
    out.write_text("", encoding="utf-8")
    for name, turns in sessions(data, a.mode):
        messages = [{"role": "system", "content": data["system"]}]
        for i, t in enumerate(turns):
            messages.append({"role": "user", "content": t["user"]})
            body = {"messages": messages, "max_tokens": a.max_tokens, "temperature": 0, **think_kwargs(a.think)}
            t0 = time.monotonic()
            try:
                r, route = chat(a.server, body)
                msg = r["choices"][0]["message"]
                text, usage, err = str(msg.get("content") or ""), r.get("usage") or {}, None
            except Exception as e:  # noqa: BLE001
                text, usage, route, err = "", {}, None, str(e)
            clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            messages.append({"role": "assistant", "content": clean or "(no answer)"})
            ok = None if t["kind"] == "free" else correct({"kind": t["kind"], "answer": t["answer"]}, text)
            rec = {"session": name, "conv": t["conv"], "turn": i + 1, "kind": t["kind"], "ok": ok, "route": route,
                   "error": err, "seconds": round(time.monotonic() - t0, 2),
                   "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                   "history_chars": sum(len(str(m["content"])) for m in messages[:-1]), "answer": final_answer(text)[:80]}
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            mark = "-- " if ok is None else ("OK " if ok else "NG ")
            print(f"{name}/{t['conv']} {i + 1:2d} {mark} {(route or '').split(';')[0]:6s} {rec['seconds']:6.1f}s "
                  f"ctx {rec['history_chars']:6d}  {rec['answer'][:40]!r}", flush=True)
    return 0


def rows(label: str) -> list[dict]:
    return [json.loads(ln) for ln in (RESULTS / f"long-{label}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]


def cmd_report(a) -> int:
    lines = ["# 長い会話の測定", "", "| 実行 | 採点したターン | 正解 | 小さい側 | 大きい側 | 側の切り替え | 秒(合計) | 最大の文脈(文字) | エラー |",
             "|---|---|---|---|---|---|---|---|---|"]
    detail = []
    for label in a.labels:
        rs = rows(label)
        scored = [r for r in rs if r["ok"] is not None]
        sides = [(r["route"] or "").split(";")[0] for r in rs]
        switches = sum(1 for p, q, rp, rq in zip(sides, sides[1:], rs, rs[1:]) if rp["session"] == rq["session"] and p and q and p != q)
        lines.append(f"| {label} | {len(scored)} | {sum(r['ok'] for r in scored)} | {sides.count('small')} | "
                     f"{sides.count('large')} | {switches} | {sum(r['seconds'] for r in rs):.0f} | "
                     f"{max(r['history_chars'] for r in rs)} | {sum(1 for r in rs if r['error'])} |")
        wrong = [f"{r['conv']}#{r['turn']}({(r['route'] or '-').split(';')[0]})" for r in scored if not r["ok"]]
        detail.append(f"- {label} で間違えたターン: {', '.join(wrong) or 'なし'}")
    recalls = []
    for label in a.labels:
        rs = rows(label)
        last = {}
        for r in rs:
            last[(r["session"], r["conv"])] = r
        ok = sum(1 for r in last.values() if r["ok"])
        recalls.append(f"- {label}: 各話題の最後の「前の話を思い出す」質問 {ok}/{len(last)} 正解")
    text = "\n".join(lines + [""] + detail + [""] + recalls) + "\n"
    (RESULTS / "long-report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def cmd_rescore(a) -> int:
    """Score stored answers again against the current conversations.json (after an answer key is fixed)."""
    data = load()
    keys = {(c["id"], t["user"]): t for c in data["conversations"] for t in c["turns"]}
    order = [(c["id"], t["user"]) for c in data["conversations"] for t in c["turns"]]
    for label in a.labels:
        path = RESULTS / f"long-{label}.jsonl"
        rs, changed = rows(label), 0
        for r in rs:
            if r["ok"] is None:
                continue
            # marathon numbers turns across all conversations, separate numbers them within each conversation
            if r["session"] == "marathon":
                key = order[r["turn"] - 1] if r["turn"] <= len(order) else None
            else:
                own = [k for k in order if k[0] == r["conv"]]
                key = own[r["turn"] - 1] if r["turn"] <= len(own) else None
            t = keys.get(key)
            if t is None:
                continue
            ok = correct({"kind": t["kind"], "answer": t["answer"]}, "答え: " + r["answer"])
            changed += ok != r["ok"]
            r["ok"] = ok
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8")
        print(f"{label}: {changed} turns changed")
    return 0


def cmd_proxy(a) -> int:
    sys.path.insert(0, str(HERE.parent.parent / "planner" / "src"))
    from gpuensemble_planner import route
    router = route.Router(route.Backend("small", a.small, think=a.small_think),
                          route.Backend("large", a.large, think=a.large_think), threshold=a.threshold)
    front = route.Front(("127.0.0.1", a.port), router, route.Stats(str(RESULTS / f"route-log-{a.port}.jsonl")))
    RESULTS.mkdir(exist_ok=True)
    print(f"route on http://127.0.0.1:{a.port}: small {a.small} (score <= {a.threshold}) / large {a.large}", flush=True)
    try:
        front.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("--server", required=True)
    pr.add_argument("--label", required=True)
    pr.add_argument("--mode", choices=("separate", "marathon"), default="separate")
    pr.add_argument("--think", default="default", choices=("default", "off", "low", "medium", "high"))
    pr.add_argument("--max-tokens", type=int, default=4096)
    pp = sub.add_parser("report")
    pp.add_argument("labels", nargs="+")
    rsc = sub.add_parser("rescore")
    rsc.add_argument("labels", nargs="+")
    px = sub.add_parser("proxy")
    px.add_argument("--small", required=True)
    px.add_argument("--large", required=True)
    px.add_argument("--small-think", default="off")
    px.add_argument("--large-think", default="low")
    px.add_argument("--threshold", type=int, default=2)
    px.add_argument("--port", type=int, default=8090)
    a = p.parse_args(argv)
    return {"run": cmd_run, "report": cmd_report, "proxy": cmd_proxy, "rescore": cmd_rescore}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
