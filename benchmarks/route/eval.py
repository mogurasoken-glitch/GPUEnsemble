"""Measure the router (planner `route`) offline: which questions the small model gets right, which the large one
does, what the judge says, and what routing at each threshold would have given.

    python eval.py answer --server http://127.0.0.1:8080 --label small --think off
    python eval.py answer --server http://127.0.0.1:8080 --label big --think low
    python eval.py judge  --server http://127.0.0.1:8080 --label small
    python eval.py report --small small --big big --judge small

Files go next to this script under results/. Standard library only; the judge is planner/src's own
(`route.ask_judge`), so it is measured exactly as the proxy runs it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "planner" / "src"))
from gpuensemble_planner import route  # noqa: E402

RESULTS = HERE / "results"
PROMPT = ("次の質問に答えてください。考え方は短くてかまいません。最後の行には「答え: 」に続けて答えだけを書いてください。\n\n")


def questions() -> list[dict]:
    return json.loads((HERE / "questions.json").read_text(encoding="utf-8"))


def think_kwargs(level: str) -> dict:
    if level == "off":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    if level in ("low", "medium", "high"):
        return {"chat_template_kwargs": {"reasoning_effort": level}}
    return {}


def chat(server: str, body: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(server.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode("utf-8"),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def final_answer(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    hits = re.findall(r"(?:答え|Answer|answer)\s*[:：]\s*(.+)", text)
    if hits:
        return hits[-1].strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def number_in(s: str) -> Fraction | None:
    s = s.replace(",", "").replace("，", "").replace("\\", "").replace("$", "")
    s = re.sub(r"\\?d?frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", s)
    m = re.search(r"-?\d+(?:\.\d+)?\s*/\s*\d+|-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return Fraction(m.group(0).replace(" ", ""))
    except (ValueError, ZeroDivisionError):
        return None


def correct(q: dict, text: str) -> bool:
    ans = final_answer(text)
    if q["kind"] == "num":
        got = number_in(ans)
        return got is not None and got == Fraction(q["answer"])
    alts = q["answer"] if isinstance(q["answer"], list) else [q["answer"]]
    low = ans.lower().replace("　", " ")
    return any(a.lower() in low for a in alts)


def cmd_answer(a) -> int:
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"answers-{a.label}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(ln)["id"] for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()}
    for q in questions():
        if q["id"] in done:
            continue
        body = {"messages": [{"role": "user", "content": PROMPT + q["question"]}], "max_tokens": a.max_tokens,
                "temperature": 0, **think_kwargs(a.think)}
        t0 = time.monotonic()
        try:
            r = chat(a.server, body)
            msg = r["choices"][0]["message"]
            text, usage = str(msg.get("content") or ""), r.get("usage") or {}
            err = None
        except Exception as e:  # noqa: BLE001
            text, usage, err = "", {}, str(e)
        rec = {"id": q["id"], "level": q["level"], "text": text, "ok": correct(q, text), "error": err,
               "seconds": round(time.monotonic() - t0, 2), "prompt_tokens": usage.get("prompt_tokens"),
               "completion_tokens": usage.get("completion_tokens")}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{q['id']} {'OK ' if rec['ok'] else 'NG '} {rec['seconds']:6.1f}s  {final_answer(text)[:60]!r}", flush=True)
    return 0


def cmd_judge(a) -> int:
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"judge-{a.label}.jsonl"
    local = route.Backend("local", a.server)
    with out.open("w", encoding="utf-8") as f:
        for q in questions():
            t0 = time.monotonic()
            score = route.ask_judge(local, PROMPT + q["question"])
            rec = {"id": q["id"], "level": q["level"], "judge": score, "heuristic": route.heuristic_score(q["question"]),
                   "seconds": round(time.monotonic() - t0, 3)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{q['id']} judge={score} heuristic={rec['heuristic']} {rec['seconds']}s", flush=True)
    return 0


def load(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in (json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip())}


def cmd_report(a) -> int:
    small, big = load(RESULTS / f"answers-{a.small}.jsonl"), load(RESULTS / f"answers-{a.big}.jsonl")
    judge = load(RESULTS / f"judge-{a.judge}.jsonl")
    qs = [q for q in questions() if q["id"] in small and q["id"] in big and q["id"] in judge]
    n = len(qs)
    lines = [f"# route 測定 ({n} 問)", "",
             f"小モデル: {a.small} / 大きいモデル: {a.big} / 判定: {a.judge}", ""]

    def acc(ids) -> str:
        ids = list(ids)
        return f"{sum(1 for i in ids if small[i]['ok'])}/{len(ids)}" if ids else "-"

    lines += ["## 難しさ（作成時のラベル）別の正解数", "", "| ラベル | 問題数 | 小モデル | 大きいモデル | 判定の平均 |", "|---|---|---|---|---|"]
    for level in ("easy", "medium", "hard"):
        ids = [q["id"] for q in qs if q["level"] == level]
        js = [judge[i]["judge"] for i in ids if judge[i]["judge"] is not None]
        lines.append(f"| {level} | {len(ids)} | {sum(small[i]['ok'] for i in ids)} | {sum(big[i]['ok'] for i in ids)} | "
                     f"{(sum(js) / len(js)):.2f} |" if js else f"| {level} | {len(ids)} | - | - | - |")
    lines += ["", "## しきい値ごとの振り分け結果", "",
              "大きいモデル側で答えた問題は大きいモデルの答えで採点。トークン比は「全部大きいモデル」の出力トークンに対する割合。", "",
              "| 判定 | しきい値 | 手元で答えた | 正解 | 手元で間違えた | 大きいモデルへ | 大きいモデルの出力トークン比 | 秒(合計) |",
              "|---|---|---|---|---|---|---|---|"]
    all_big_tokens = sum(big[q["id"]]["completion_tokens"] or 0 for q in qs) or 1
    rows = []
    for how in ("judge", "heuristic"):
        for t in (1, 2, 3, 4):
            local_ids = [q["id"] for q in qs if (judge[q["id"]][how] or 5) <= t]
            strong_ids = [q["id"] for q in qs if q["id"] not in local_ids]
            ok = sum(small[i]["ok"] for i in local_ids) + sum(big[i]["ok"] for i in strong_ids)
            wrong_local = sum(not small[i]["ok"] for i in local_ids)
            tokens = sum(big[i]["completion_tokens"] or 0 for i in strong_ids)
            secs = sum(small[i]["seconds"] for i in local_ids) + sum(big[i]["seconds"] for i in strong_ids) + \
                sum(judge[i]["seconds"] for i in (q["id"] for q in qs))
            rows.append((how, t, len(local_ids), ok, wrong_local, len(strong_ids), tokens / all_big_tokens, secs))
    for how, t, nl, ok, wl, ns, tr, secs in rows:
        lines.append(f"| {how} | {t} | {nl} | {ok}/{n} | {wl} | {ns} | {tr:.0%} | {secs:.0f} |")
    ok_small = sum(small[q["id"]]["ok"] for q in qs)
    ok_big = sum(big[q["id"]]["ok"] for q in qs)
    oracle = sum(1 for q in qs if small[q["id"]]["ok"] or big[q["id"]]["ok"])
    oracle_local = sum(1 for q in qs if small[q["id"]]["ok"])
    lines += ["", "## 比較", "",
              f"- 全部 小モデル: {ok_small}/{n} 正解、{sum(small[q['id']]['seconds'] for q in qs):.0f} 秒",
              f"- 全部 大きいモデル: {ok_big}/{n} 正解、{sum(big[q['id']]['seconds'] for q in qs):.0f} 秒",
              f"- 理想の振り分け（小モデルが正解できる問題だけ手元）: {oracle}/{n} 正解、手元 {oracle_local} 問", ""]
    disagree = [q["id"] for q in qs if not small[q["id"]]["ok"] and (judge[q["id"]]["judge"] or 5) <= a.threshold]
    lines += ["", f"## しきい値 {a.threshold} で手元に回して間違えた問題", "", ", ".join(disagree) or "なし"]
    text = "\n".join(lines) + "\n"
    (RESULTS / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # a Windows console (cp932) cannot print every character ("H₂O")
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pa = sub.add_parser("answer")
    pa.add_argument("--server", required=True)
    pa.add_argument("--label", required=True)
    pa.add_argument("--think", default="default", choices=("default", "off", "low", "medium", "high"))
    pa.add_argument("--max-tokens", type=int, default=4096)
    pj = sub.add_parser("judge")
    pj.add_argument("--server", required=True)
    pj.add_argument("--label", required=True)
    pr = sub.add_parser("report")
    pr.add_argument("--small", required=True)
    pr.add_argument("--big", required=True)
    pr.add_argument("--judge", required=True)
    pr.add_argument("--threshold", type=int, default=route.DEFAULT_THRESHOLD)
    a = p.parse_args(argv)
    return {"answer": cmd_answer, "judge": cmd_judge, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
