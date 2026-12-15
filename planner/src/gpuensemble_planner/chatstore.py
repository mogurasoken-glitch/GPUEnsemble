"""Saved chats: the conversations of GPUEnsemble's chat pages, kept on this PC.

The chat pages (``enginepage`` for a model run by llama.cpp or the own engine,
``chatpage`` for the concerto mode) used to keep the conversation in the
browser tab only: a reload, closing the browser or starting another model lost
it. Now each conversation is a JSON file in ``<home>/chats``, saved by the page
after every turn, and both pages show the list of them, so a chat started with
one model can be opened and continued with another, in either mode.

The messages are kept in a form that belongs to no model: the user's text (and
the pictures they added, as ``data:`` URLs), the answer's text, and notes on who
answered (``model``, the concerto mode's ``info``, the speed). The page turns
them into a request for the model now running. A conversation longer than the
new model's context is carried on by the handoff (``handoff.Handoff``): its
older part is summarized into a memo first. Memos are kept by the hash of the
messages they summarize, so a memo written while one model ran is reused by the
next one.

The HTTP side (``handle``) is served by the handoff proxy (``handoff.Front``) and
the concerto mode's gateway, under ``/gpuensemble/chats``. Chats are private:
only a page opened on this PC (a request from 127.0.0.1 or ::1) reads or writes
them, even when the API listens on the LAN.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import threading
from pathlib import Path

PREFIX = "/gpuensemble/chats"
CHAT_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{8}$")
MAX_BYTES = 64 * 1024 * 1024  # one conversation's file; pictures make it large
TITLE_CHARS = 200
LOCAL = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}


def folder_of(home: str) -> str:
    return os.path.join(home, "chats")


def summary_of(record: dict) -> dict:
    """What the list shows of one conversation."""
    msgs = record.get("messages") or []
    return {"id": record.get("id"), "title": record.get("title") or "", "created": record.get("created"),
            "updated": record.get("updated"), "model": record.get("model") or "", "mode": record.get("mode") or "",
            "turns": sum(1 for m in msgs if isinstance(m, dict) and m.get("role") == "user")}


class Store:
    """Conversations on disk, one JSON file per conversation (``<id>.json``)."""

    def __init__(self, folder: str) -> None:
        self.dir = Path(folder)
        self.lock = threading.Lock()
        self._seen: dict[str, tuple[float, int, dict]] = {}  # file -> (mtime, size, summary): the list reads less

    def path(self, chat_id: str) -> Path:
        if not CHAT_ID.match(chat_id or ""):
            raise ValueError("not a chat id")
        return self.dir / (chat_id + ".json")

    def list(self) -> list[dict]:
        out = []
        try:
            files = list(self.dir.glob("*.json"))
        except OSError:
            return []
        for f in files:
            if not CHAT_ID.match(f.stem):
                continue
            try:
                st = f.stat()
                seen = self._seen.get(f.name)
                if seen and seen[0] == st.st_mtime and seen[1] == st.st_size:
                    out.append(seen[2])
                    continue
                s = summary_of(json.loads(f.read_text(encoding="utf-8")))
                s["id"] = f.stem
                self._seen[f.name] = (st.st_mtime, st.st_size, s)
                out.append(s)
            except (OSError, ValueError):
                continue  # a file being written, or not ours
        out.sort(key=lambda s: str(s.get("updated") or ""), reverse=True)
        return out

    def get(self, chat_id: str) -> dict | None:
        try:
            record = json.loads(self.path(chat_id).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        record["id"] = chat_id
        return record

    def put(self, chat_id: str, record: dict) -> dict:
        """Saves the whole conversation (the page sends it all after each turn): its summary."""
        p = self.path(chat_id)
        messages = record.get("messages")
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            raise ValueError("messages must be a list of objects")
        now = datetime.datetime.now().isoformat(timespec="milliseconds")  # (local time; two saves in a second keep their order)
        with self.lock:
            old = self.get(chat_id) or {}
            keep = {"id": chat_id, "title": str(record.get("title") or old.get("title") or "")[:TITLE_CHARS],
                    "created": old.get("created") or record.get("created") or now, "updated": now,
                    "model": str(record.get("model") or "")[:200], "mode": str(record.get("mode") or "")[:40],
                    "messages": messages}
            raw = json.dumps(keep, ensure_ascii=False, indent=1).encode("utf-8")
            if len(raw) > MAX_BYTES:
                raise ValueError(f"the conversation is larger than {MAX_BYTES // (1024 * 1024)} MB")
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(raw)
            os.replace(tmp, p)
            self._seen.pop(p.name, None)
        return summary_of(keep)

    def rename(self, chat_id: str, title: str) -> dict | None:
        with self.lock:
            record = self.get(chat_id)
            if record is None:
                return None
            record["title"] = str(title or "").strip()[:TITLE_CHARS]
            p = self.path(chat_id)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, p)  # the date stays: a new name is no new turn
            self._seen.pop(p.name, None)
        return summary_of(record)

    def delete(self, chat_id: str) -> bool:
        with self.lock:
            try:
                self.path(chat_id).unlink()
            except FileNotFoundError:
                return False
            self._seen.pop(chat_id + ".json", None)
        return True


def handle(store: Store | None, method: str, path: str, body: bytes | None, client: str) -> tuple[int, dict] | None:
    """The answer to a request under ``PREFIX`` as (status, JSON), or None for another path.

    ``GET /gpuensemble/chats`` lists them (newest first), ``GET .../<id>`` reads one, ``PUT .../<id>``
    saves one (``{"title", "model", "mode", "messages"}``), ``PATCH .../<id>`` renames it
    (``{"title"}``), ``DELETE .../<id>`` deletes it."""
    if path != PREFIX and not path.startswith(PREFIX + "/"):
        return None
    if store is None:
        return 404, {"error": {"message": "chats are not saved here"}}
    if client not in LOCAL:
        return 403, {"error": {"message": "saved chats are read only from this PC"}}
    rest = path[len(PREFIX):].strip("/")
    try:
        if not rest:
            if method == "GET":
                return 200, {"chats": store.list()}
            return 405, {"error": {"message": "GET only"}}
        if not CHAT_ID.match(rest):
            return 404, {"error": {"message": "no such chat"}}
        if method == "GET":
            record = store.get(rest)
            return (200, record) if record is not None else (404, {"error": {"message": "no such chat"}})
        if method == "DELETE":
            return (200, {"deleted": rest}) if store.delete(rest) else (404, {"error": {"message": "no such chat"}})
        if method in ("PUT", "PATCH"):
            try:
                payload = json.loads((body or b"{}").decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as e:
                return 400, {"error": {"message": f"not JSON: {e}"}}
            if not isinstance(payload, dict):
                return 400, {"error": {"message": "a JSON object is wanted"}}
            if method == "PUT":
                return 200, store.put(rest, payload)
            found = store.rename(rest, payload.get("title") or "")
            return (200, found) if found is not None else (404, {"error": {"message": "no such chat"}})
        return 405, {"error": {"message": "GET, PUT, PATCH or DELETE"}}
    except ValueError as e:
        return 400, {"error": {"message": str(e)}}
    except OSError as e:
        return 500, {"error": {"message": f"the chat could not be saved: {e}"}}


# The list of saved chats, shared by both pages: a side panel (a drawer on a narrow window). The page
# gives it four things (Chats.init): open(messages) shows a conversation, busy() says an answer is on
# its way (opening another one stops it first), stop() stops it, and the labels.
STYLE = r"""
#chats { width: 250px; flex: none; background: var(--chrome); border-right: 1px solid var(--line); display: flex;
  flex-direction: column; min-height: 0; }
#chats[hidden] { display: none; }
#chats .top { padding: 10px; border-bottom: 1px solid var(--line); }
#chats .top button { width: 100%; }
#chatlist { flex: 1; overflow-y: auto; padding: 6px; }
.chatitem { padding: 6px 8px; border-radius: 8px; cursor: pointer; margin-bottom: 2px; position: relative; }
.chatitem:hover { background: var(--surface); }
.chatitem.on { background: var(--soft); }
.chatitem .t { font-size: 13px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; padding-right: 44px; }
.chatitem .d { font-size: 11px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.chatitem .acts { position: absolute; top: 4px; right: 4px; display: none; }
.chatitem:hover .acts, .chatitem.on .acts { display: block; }
.chatitem .acts button { background: transparent; color: var(--muted); padding: 0 4px; font-size: 13px; font-weight: 400; }
.chatitem .acts button:hover { color: var(--ink); }
#chats .empty { font-size: 12px; color: var(--muted); padding: 8px; }
#chats .note { font-size: 11px; color: var(--muted); padding: 8px 10px; border-top: 1px solid var(--line); }
#shell { flex: 1; display: flex; min-height: 0; }
#page { flex: 1; display: flex; flex-direction: column; min-width: 0; }
#chatsToggle { display: none; padding: 4px 12px; }
.loaded { max-width: 860px; margin: 0 auto 14px; font-size: 12px; color: var(--muted); text-align: center; }
@media (max-width: 760px) {
  #chats { position: fixed; z-index: 5; top: 0; bottom: 0; left: 0; box-shadow: 0 0 24px rgba(0,0,0,.5); }
  #chats.closed { display: none; }
  #chatsToggle { display: inline-block; }
}
"""

SCRIPT = r"""
// A model as people read it: llama-server names a model by the path it was given (C:\\...\\gpt-oss-120b-mxfp4-00001-of-00003.gguf);
// the page shows the file's name, without .gguf and the part number of a split file.
function shortModel(s) {
  const base = String(s || "").split(/[\\/]/).pop();
  return base.replace(/\.gguf$/i, "").replace(/-\d{5}-of-\d{5}$/, "");
}
const Chats = (() => {
  const API = "/gpuensemble/chats";
  const JA_ = (navigator.language || "ja").toLowerCase().startsWith("ja");
  const T = JA_ ? {
    fresh: "＋ 新しい会話", none: "保存した会話はまだありません", rename: "名前を変える", del: "削除",
    ask: "会話の名前", sure: "この会話を削除しますか？（元に戻せません）", toggle: "履歴",
    note: "会話はこの PC の GPUEnsemble に保存されます。別のモデルで開いても続けられます。",
    off: "保存できませんでした: ", local: "履歴はこの PC で開いたときだけ使えます。",
    loaded: "保存した会話を開きました。続けて送るといま動いているモデルが答えます。",
  } : {
    fresh: "+ New chat", none: "No saved chats yet", rename: "Rename", del: "Delete",
    ask: "Name of the chat", sure: "Delete this chat? (This cannot be undone)", toggle: "Chats",
    note: "Chats are saved by GPUEnsemble on this PC. You can go on with another model.",
    off: "Not saved: ", local: "Saved chats are only shown on this PC.",
    loaded: "A saved chat is open: the model running now answers what you send next.",
  };
  let hooks = null, current = null, items = [], usable = true;
  const el = id => document.getElementById(id);
  const esc_ = s => String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  function newId() {
    const d = new Date(), p = n => String(n).padStart(2, "0");
    const hex = [...crypto.getRandomValues(new Uint8Array(4))].map(b => b.toString(16).padStart(2, "0")).join("");
    return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}-${hex}`;
  }
  function titleOf(messages) {
    const first = messages.find(m => m.role === "user");
    const text = first ? String(first.content || "").replace(/\s+/g, " ").trim() : "";
    return text.length > 40 ? text.slice(0, 40) + "…" : text || (JA_ ? "（画像）" : "(picture)");
  }
  function when(s) {
    const d = new Date(s || "");
    if (isNaN(d)) return "";
    return d.toLocaleString(JA_ ? "ja-JP" : undefined, {month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit"});
  }
  function draw() {
    const list = el("chatlist");
    if (!items.length) { list.innerHTML = `<div class="empty">${T.none}</div>`; return; }
    list.innerHTML = "";
    for (const c of items) {
      const div = document.createElement("div");
      div.className = "chatitem" + (current && current.id === c.id ? " on" : "");
      div.innerHTML = `<div class="t" title="${esc_(c.title)}">${esc_(c.title || "…")}</div>` +
        `<div class="d">${esc_(when(c.updated))}${c.model ? " · " + esc_(shortModel(c.model)) : ""}</div>` +
        `<div class="acts"><button type="button" title="${T.rename}">✎</button><button type="button" title="${T.del}">🗑</button></div>`;
      div.onclick = () => open(c.id);
      const [ren, del] = div.querySelectorAll(".acts button");
      ren.onclick = e => { e.stopPropagation(); rename(c); };
      del.onclick = e => { e.stopPropagation(); remove(c); };
      list.appendChild(div);
    }
  }
  async function refresh() {
    try {
      const r = await fetch(API, {cache: "no-store"});
      if (!r.ok) throw new Error(r.status === 403 ? T.local : String(r.status));
      items = (await r.json()).chats || [];
      usable = true;
      draw();
    } catch (e) {
      usable = false;
      el("chats").hidden = true;
      el("chatsToggle").hidden = true;
    }
  }
  function closeDrawer() { if (window.innerWidth <= 760) el("chats").classList.add("closed"); }
  async function open(id) {
    if (hooks.busy()) hooks.stop();
    try {
      const r = await fetch(`${API}/${id}`, {cache: "no-store"});
      if (!r.ok) throw new Error(String(r.status));
      const rec = await r.json();
      current = {id: rec.id, title: rec.title, created: rec.created};
      window.history.replaceState(null, "", "#c=" + rec.id);
      hooks.open(rec.messages || []);
      const note = document.createElement("div");
      note.className = "loaded";
      note.textContent = T.loaded;
      el("log").prepend(note);
      draw();
      closeDrawer();
    } catch (e) {
      if (location.hash === "#c=" + id) window.history.replaceState(null, "", location.pathname);
      refresh();
    }
  }
  function fresh() {
    if (hooks.busy()) hooks.stop();
    current = null;
    window.history.replaceState(null, "", location.pathname);
    hooks.open([]);
    draw();
    closeDrawer();
  }
  // The page calls this after each turn with the whole conversation (its own messages).
  async function save(messages, model, mode) {
    if (!usable || !messages.length) return;
    if (!current) {
      current = {id: newId(), title: titleOf(messages), created: null};
      window.history.replaceState(null, "", "#c=" + current.id);
    }
    try {
      const r = await fetch(`${API}/${current.id}`, {
        method: "PUT", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({title: current.title, model: model || "", mode: mode || "", messages}),
      });
      if (!r.ok) throw new Error(((await r.json().catch(() => ({}))).error || {}).message || String(r.status));
      refresh();
    } catch (e) {
      el("chatsNote").textContent = T.off + (e.message || e);
    }
  }
  async function rename(c) {
    const title = prompt(T.ask, c.title || "");
    if (title === null) return;
    await fetch(`${API}/${c.id}`, {method: "PATCH", headers: {"Content-Type": "application/json"},
                                   body: JSON.stringify({title})}).catch(() => {});
    if (current && current.id === c.id) current.title = title;
    refresh();
  }
  async function remove(c) {
    if (!confirm(T.sure)) return;
    await fetch(`${API}/${c.id}`, {method: "DELETE"}).catch(() => {});
    if (current && current.id === c.id) fresh();
    refresh();
  }
  function init(h) {
    hooks = h;
    el("chatsFresh").textContent = T.fresh;
    el("chatsFresh").onclick = fresh;
    el("chatsNote").textContent = T.note;
    el("chatsToggle").textContent = T.toggle;
    el("chatsToggle").onclick = () => el("chats").classList.toggle("closed");
    if (window.innerWidth <= 760) el("chats").classList.add("closed");
    document.querySelector("main").addEventListener("click", closeDrawer);
    refresh().then(() => {
      const m = /^#c=([0-9]{8}-[0-9]{6}-[0-9a-f]{8})$/.exec(location.hash);
      if (m && usable) open(m[1]);  // a reload keeps the conversation it showed
    });
  }
  return {init, save, fresh, refresh, id: () => current && current.id};
})();
"""

# The panel's place in the page: before the page's own header, main and footer (wrapped in #page).
PANEL = r"""<div id="shell">
<aside id="chats">
  <div class="top"><button type="button" id="chatsFresh"></button></div>
  <div id="chatlist"></div>
  <div class="note" id="chatsNote"></div>
</aside>
<div id="page">"""
PANEL_END = "</div></div>"


def into(page: str) -> str:
    """``page`` (one of the chat pages) with the list of saved chats: its style, the panel around the
    page's body, the script before the page's own. The page calls ``Chats.init`` and ``Chats.save``."""
    page = page.replace("</style>", STYLE + "</style>", 1)
    page = page.replace("<body>\n", "<body>\n" + PANEL + "\n", 1)
    page = page.replace("<script>\n", PANEL_END + "\n<script>\n" + SCRIPT + "\n", 1)
    return page
