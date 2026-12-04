"""The chat page of an ensemble model (``GET /chat`` on the handoff proxy).

One self-contained HTML page with the look of the concerto mode's page (its
styles are taken from ``chatpage``), no files to fetch: the app's "Open chat"
opens it in the browser, whether llama.cpp or GPUEnsemble's own engine runs the
model. llama-server brings a chat page of its own and keeps it at ``/``;
gpue-server has none, so with the own engine this page is also at ``/``.

It talks to the same port only: ``POST /v1/chat/completions`` with ``stream:
true`` (the thinking arrives as ``reasoning_content`` and is shown folded
above the answer; the last chunk's ``timings`` give the speed), ``GET
/v1/models`` for the model's name, and ``/gpuensemble/chats`` (``chatstore``):
each conversation is saved on this PC after every turn and listed at the side,
so it can be opened again, also after another model was started. Long chats are
carried on by the proxy's handoff, whose notes arrive as part of the answer.
"""

from . import chatpage, chatstore, web

STYLE = chatpage._PAGE.split("<style>", 1)[1].split("</style>", 1)[0]

PAGE = r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GPUEnsemble Chat</title>
<style>__STYLE__
header { display: flex; align-items: center; gap: 12px; }
header h1 { flex: 1; }
#model { font-size: 12px; color: var(--muted); }
details.think { margin: 0 0 8px; font-size: 13px; color: var(--muted); }
details.think summary { cursor: pointer; }
details.think div { white-space: pre-wrap; border-left: 2px solid var(--line); padding-left: 10px; margin-top: 4px; }
</style>
</head>
<body>
<header>
  <button type="button" id="chatsToggle" class="ghost"></button>
  <h1>GPUEnsemble <span id="mode"></span></h1>
  <span id="model"></span>
  <button type="button" id="clear" class="ghost"></button>
</header>
<main><div id="log"></div></main>
<footer>
  <form id="form">
    <textarea id="input" rows="1"></textarea>
    <button type="submit" id="send"></button>
    <button type="button" id="stop" class="ghost" hidden></button>
  </form>
  <div class="hint" id="hint"></div>
</footer>
<script>
"use strict";
const JA = (navigator.language || "ja").toLowerCase().startsWith("ja");
const OWN = __OWN__;
const L = JA ? {
  mode: OWN ? "独自エンジン（ベータ）" : "アンサンブル", send: "送信", stop: "止める", clear: "新しい会話",
  hint: "Enter で送信、Shift+Enter で改行。会話はこの PC に保存され、左の一覧から開けます。長い会話は、古い部分を要約して引き継ぎます。",
  placeholder: "質問や頼みたいことを書いてください", thinking: "考えていること", failed: "答えられませんでした",
  speed: "トークン/秒", read: "読み込み", tokens: "トークン", picturesNote: "枚の画像",
} : {
  mode: OWN ? "own engine (beta)" : "Ensemble", send: "Send", stop: "Stop", clear: "New chat",
  hint: "Enter sends, Shift+Enter adds a line. Chats are saved on this PC and listed at the side. "
        + "A long chat goes on: its older part is summarized.",
  placeholder: "Ask anything", thinking: "Thinking", failed: "No answer",
  speed: "tokens/s", read: "read", tokens: "tokens", picturesNote: " picture(s)",
};
const $ = id => document.getElementById(id);
$("mode").textContent = L.mode;
$("send").textContent = L.send;
$("stop").textContent = L.stop;
$("clear").textContent = L.clear;
$("hint").textContent = L.hint;
$("input").placeholder = L.placeholder;

// The conversation as it is saved (chatstore): {role, content, reasoning?, pictures?, model?, speed?, info?}.
let history = [];
let controller = null;
let modelName = "";

function esc(s) {
  return s.replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
}
// Markdown, the little of it the models use: code blocks, inline code, bold.
__PROSE__function render(text) {
  return String(text || "").split(/```/).map((part, i) => {
    if (i % 2 === 0) {
      return prose(esc(part).replace(/`([^`\n]+)`/g, "<code>$1</code>")
                      .replace(/\*\*([^*\n]+)\*\*/g, "<b>$1</b>"));
    }
    const nl = part.indexOf("\n");
    return `<pre><code>${esc(nl >= 0 ? part.slice(nl + 1) : part)}</code></pre>`;
  }).join("");
}
function add(cls, html) {
  const div = document.createElement("div");
  div.className = "msg " + cls;
  div.innerHTML = html;
  $("log").appendChild(div);
  div.scrollIntoView({block: "end"});
  return div;
}
// What is sent: text only (this page's models do not read pictures; a chat from the concerto mode may have them).
function outgoing() {
  return history.map(m => {
    const n = (m.pictures || []).length;
    return {role: m.role, content: n ? `[${n}${L.picturesNote}] ${m.content || ""}` : (m.content || "")};
  });
}
function speedLine(t) {
  return `${t.predicted_per_second.toFixed(1)} ${L.speed}` +
    (t.prompt_n ? ` · ${L.read} ${t.prompt_n} ${L.tokens} ${(t.prompt_ms / 1000).toFixed(1)} s` : "");
}
function showUser(m) {
  const div = add("user", render(m.content));
  if ((m.pictures || []).length) {
    const thumbs = document.createElement("div");
    thumbs.className = "thumbs";
    for (const url of m.pictures) {
      if (!/^data:image\//.test(url)) continue;
      const img = document.createElement("img");
      img.src = url;
      thumbs.appendChild(img);
    }
    div.appendChild(thumbs);
  }
}
function showBot(m) {
  const bot = add("bot", "");
  if (m.reasoning) {
    const think = document.createElement("details");
    think.className = "think";
    think.innerHTML = `<summary>${L.thinking}</summary><div></div>`;
    think.lastChild.textContent = m.reasoning;
    bot.appendChild(think);
  }
  const body = document.createElement("div");
  body.innerHTML = render(m.content);
  bot.appendChild(body);
  Web.show(bot, m.web);
  const said = [m.model, m.speed].filter(Boolean).join(" · ");
  if (said) {
    const who = document.createElement("div");
    who.className = "who";
    who.textContent = said;
    bot.appendChild(who);
  }
}

async function ask(text) {
  history.push({role: "user", content: text});
  add("user", render(text));
  const bot = add("bot", "");
  const think = document.createElement("details");
  think.className = "think";
  think.hidden = true;
  think.innerHTML = `<summary>${L.thinking}</summary><div></div>`;
  const body = document.createElement("div");
  bot.append(think, body);
  let answer = "", thought = "", timings = null;
  Web.begin();
  const webOn = Web.field();
  controller = new AbortController();
  $("send").disabled = true;
  $("stop").hidden = false;
  const mine = history;  // another conversation opened meanwhile is not written into
  try {
    const r = await fetch("/v1/chat/completions", {
      method: "POST", headers: {"Content-Type": "application/json"}, signal: controller.signal,
      body: JSON.stringify(Object.assign({messages: outgoing(), stream: true}, webOn ? {gpuensemble_web: webOn} : {})),
    });
    if (!r.ok) throw new Error((await r.text()).slice(0, 300));
    const reader = r.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += decoder.decode(value, {stream: true});
      let at;
      while ((at = buf.indexOf("\n\n")) >= 0) {
        const event = buf.slice(0, at);
        buf = buf.slice(at + 2);
        for (const line of event.split("\n")) {
          if (!line.startsWith("data: ")) continue;
          const data = line.slice(6);
          if (data === "[DONE]") continue;
          const chunk = JSON.parse(data);
          if (chunk.error) throw new Error(chunk.error.message || JSON.stringify(chunk.error));
          if (chunk.x_web) { Web.event(chunk.x_web, bot); continue; }
          if (chunk.timings) timings = chunk.timings;
          const delta = (chunk.choices && chunk.choices[0] && chunk.choices[0].delta) || {};
          if (delta.reasoning_content) {
            thought += delta.reasoning_content;
            think.hidden = false;
            think.lastChild.textContent = thought;
          }
          if (delta.content) {
            answer += delta.content;
            body.innerHTML = render(answer);
          }
          bot.scrollIntoView({block: "end"});
        }
      }
    }
  } catch (e) {
    if (e.name !== "AbortError") {
      bot.classList.add("error");
      body.innerHTML = render(answer) + `<div class="who">${L.failed}: ${esc(String(e.message || e))}</div>`;
    }
  } finally {
    controller = null;
    $("send").disabled = false;
    $("stop").hidden = true;
  }
  const speed = timings && timings.predicted_n ? speedLine(timings) : "";
  const sources = Web.used();
  if (sources.length && mine === history) Web.show(bot, sources);
  if (answer) {
    mine.push(Object.assign({role: "assistant", content: answer, model: modelName},
                            thought ? {reasoning: thought} : {}, speed ? {speed} : {},
                            sources.length ? {web: sources} : {}));
  } else if (mine[mine.length - 1] && mine[mine.length - 1].role === "user") {
    mine.pop();  // the question got no answer: it is not part of the conversation
  }
  if (speed && mine === history) {
    const who = document.createElement("div");
    who.className = "who";
    who.textContent = [modelName, speed].filter(Boolean).join(" · ");
    bot.appendChild(who);
  }
  if (answer && mine === history) Chats.save(history, modelName, OWN ? "own" : "ensemble");
}

$("form").addEventListener("submit", e => {
  e.preventDefault();
  const text = $("input").value.trim();
  if (!text || controller) return;
  $("input").value = "";
  $("input").style.height = "";
  ask(text);
});
$("input").addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("form").requestSubmit(); }
});
$("input").addEventListener("input", e => {
  e.target.style.height = "";
  e.target.style.height = Math.min(e.target.scrollHeight, 200) + "px";
});
$("stop").addEventListener("click", () => controller && controller.abort());
$("clear").addEventListener("click", () => Chats.fresh());
Chats.init({
  busy: () => controller !== null,
  stop: () => controller && controller.abort(),
  open: messages => {
    history = messages.filter(m => m && (m.role === "user" || m.role === "assistant"));
    Web.reset();
    $("log").innerHTML = "";
    for (const m of history) (m.role === "user" ? showUser : showBot)(m);
    $("input").focus();
  },
});
Web.init();
fetch("/v1/models").then(r => r.json()).then(j => {
  const id = j && j.data && j.data[0] && j.data[0].id;
  if (id) { modelName = id; $("model").textContent = id; }
}).catch(() => {});
$("input").focus();
</script>
</body>
</html>
"""


def page(own: bool) -> str:
    """The page for a model that llama.cpp (``own`` False) or the own engine runs, with the saved chats."""
    return web.into(chatstore.into(_PAGE.replace("__STYLE__", STYLE).replace("__PROSE__", chatpage.PROSE).replace("__OWN__", "true" if own else "false")))


_PAGE = PAGE
PAGE = page(True)  # (the own engine's, as before)
