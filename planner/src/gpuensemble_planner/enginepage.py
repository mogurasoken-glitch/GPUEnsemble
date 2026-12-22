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

from . import cadenza, chatpage, chatstore, voice, web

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
  <button type="button" id="think" class="ghost"></button>
  <button type="button" id="clear" class="ghost"></button>
</header>
<main><div id="log"></div></main>
<footer>
  <div id="tray"></div>
  <form id="form">
    <button type="button" id="attach" class="ghost" hidden></button>
    <input type="file" id="file" accept="image/*" multiple hidden>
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
// The model was started with its picture reader (`up --see`): pictures can be attached, as in the concerto page.
const SEE = __SEE__;
const MAX_SIDE = __MAX_SIDE__;
const L = JA ? {
  mode: OWN ? "Legato エンジン（ベータ）" : "アンサンブル", send: "送信", stop: "止める", clear: "新しい会話",
  hint: "Enter で送信、Shift+Enter で改行。会話はこの PC に保存され、左の一覧から開けます。長い会話は、古い部分を要約して引き継ぎます。",
  placeholder: "質問や頼みたいことを書いてください", thinking: "考えていること", failed: "答えられませんでした",
  speed: "トークン/秒", read: "読み込み", tokens: "トークン", picturesNote: "枚の画像",
  attach: "画像", attachTitle: "画像を添付（貼り付け・ドロップもできます）", remove: "外す", aboutPicture: "この画像について教えてください。",
  seeHint: "画像は、ボタン・貼り付け・ドロップで添付できます。",
  think: {normal: "考える: ふつう", low: "考える: 短め", off: "考える: オフ"},
  thinkTitle: "答える前に考える長さ。押すたびに ふつう → 短め → オフ。短めは長い質問で答えが早く出ます。オフは考えずにすぐ答えます（難しい問題では間違えやすくなります）。",
} : {
  mode: OWN ? "Legato engine (beta)" : "Ensemble", send: "Send", stop: "Stop", clear: "New chat",
  hint: "Enter sends, Shift+Enter adds a line. Chats are saved on this PC and listed at the side. "
        + "A long chat goes on: its older part is summarized.",
  placeholder: "Ask anything", thinking: "Thinking", failed: "No answer",
  speed: "tokens/s", read: "read", tokens: "tokens", picturesNote: " picture(s)",
  attach: "Picture", attachTitle: "Attach pictures (or paste or drop them)", remove: "Remove", aboutPicture: "What is in this picture?",
  seeHint: "Attach pictures with the button, by pasting or by dropping them.",
  think: {normal: "Thinking: normal", low: "Thinking: short", off: "Thinking: off"},
  thinkTitle: "How long the model thinks before it answers. Each press: normal, short, off. Short answers long "
              + "questions sooner; off answers at once (more mistakes on hard problems).",
};
const $ = id => document.getElementById(id);
$("mode").textContent = L.mode;
$("send").textContent = L.send;
$("stop").textContent = L.stop;
$("clear").textContent = L.clear;
// How long the model thinks (kept on this PC): "low" asks the chat template for reasoning_effort low, "off" turns
// thinking off with enable_thinking (Qwen's switch; gpt-oss always thinks a little). Not both at once: Qwen4's
// template refuses enable_thinking=false together with a reasoning_effort (see thinking.py).
const THINK = ["normal", "low", "off"];
let thinkLevel = THINK.includes(localStorage.getItem("gpue-think")) ? localStorage.getItem("gpue-think") : "normal";
function drawThink() { $("think").textContent = L.think[thinkLevel]; $("think").title = L.thinkTitle; }
$("think").onclick = () => {
  thinkLevel = THINK[(THINK.indexOf(thinkLevel) + 1) % THINK.length];
  localStorage.setItem("gpue-think", thinkLevel);
  drawThink();
};
drawThink();
function thinkFields() {
  if (thinkLevel === "low") return {chat_template_kwargs: {reasoning_effort: "low"}};
  if (thinkLevel === "off") return {chat_template_kwargs: {enable_thinking: false}};
  return {};
}
$("hint").textContent = L.hint + (SEE ? " " + L.seeHint : "");
$("attach").textContent = L.attach;
$("attach").title = L.attachTitle;
$("attach").hidden = !SEE;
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
// What is sent. A model without its picture reader gets text only (a chat from the concerto mode may have
// pictures: they become a note). With it (SEE), the latest user message with pictures keeps them and older ones
// become a note, so each question does not carry every picture again.
function outgoing() {
  let last = -1;
  if (SEE) history.forEach((m, i) => { if (m.role === "user" && (m.pictures || []).length) last = i; });
  return history.map((m, i) => {
    const pics = (m.pictures || []).filter(url => /^data:image\//.test(url));
    const text = Voice.said(m);
    if (i === last && pics.length)
      return {role: m.role, content: [{type: "text", text}, ...pics.map(url => ({type: "image_url", image_url: {url}}))]};
    const n = (m.pictures || []).length;
    return {role: m.role, content: n ? `[${n}${L.picturesNote}] ${text}` : text};
  });
}
// Pictures to send with the next message (data: URLs), made smaller in the browser: JPEG, at most MAX_SIDE
// on the long side (as the concerto page does).
let pending = [];
function shrink(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const k = Math.min(1, MAX_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
      const c = document.createElement("canvas");
      c.width = Math.max(1, Math.round(img.naturalWidth * k));
      c.height = Math.max(1, Math.round(img.naturalHeight * k));
      const g = c.getContext("2d");
      g.fillStyle = "#fff";  // a transparent PNG would turn black in a JPEG
      g.fillRect(0, 0, c.width, c.height);
      g.drawImage(img, 0, 0, c.width, c.height);
      URL.revokeObjectURL(url);
      resolve(c.toDataURL("image/jpeg", 0.9));
    };
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("not a picture")); };
    img.src = url;
  });
}
async function addFiles(files) {
  if (!SEE) return;
  for (const f of files) {
    if (!f.type.startsWith("image/")) continue;
    try { pending.push(await shrink(f)); } catch (e) { /* not a picture the browser can read */ }
  }
  showTray();
}
function showTray() {
  const tray = $("tray");
  tray.innerHTML = "";
  pending.forEach((url, i) => {
    const t = document.createElement("div");
    t.className = "thumb";
    const img = document.createElement("img");
    img.src = url;
    const x = document.createElement("button");
    x.type = "button";
    x.textContent = "×";
    x.title = L.remove;
    x.onclick = () => { pending.splice(i, 1); showTray(); };
    t.append(img, x);
    tray.appendChild(t);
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
  return div;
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
  Cadenza.mark(bot, m);
  Web.show(bot, m.web);
  const said = [shortModel(m.model), m.speed].filter(Boolean).join(" · ");
  if (said) {
    const who = document.createElement("div");
    who.className = "who";
    who.textContent = said;
    bot.appendChild(who);
  }
  decorate(bot, m.content);
}

async function ask(text, pics) {
  pics = pics || [];
  history.push(Object.assign({role: "user", content: text}, pics.length ? {pictures: pics} : {}, Voice.heard()));
  const userDiv = showUser(history[history.length - 1]);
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
      body: JSON.stringify(Object.assign({messages: outgoing(), stream: true, gpuensemble_setup: true}, thinkFields(), webOn ? {gpuensemble_web: webOn} : {})),
    });
    if (!r.ok) throw new Error(r.status + " " + (await r.text()).slice(0, 300));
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
          if (chunk.x_runaway) {
            // the answer ran into repeating itself: its repeated end is cut and the model goes on from there
            const chars = Array.from(answer);
            answer = chars.slice(0, Math.max(0, chars.length - (chunk.x_runaway.cut || 0))).join("");
            body.innerHTML = render(answer);
            const note = document.createElement("div");
            note.className = "who";
            note.textContent = (chunk.x_runaway.note || "").replace(/^>\s*/, "").trim();
            bot.insertBefore(note, body.nextSibling);
            continue;
          }
          if (chunk.timings) timings = chunk.timings;
          const delta = (chunk.choices && chunk.choices[0] && chunk.choices[0].delta) || {};
          const was = nearBottom();
          if (delta.reasoning_content) {
            thought += delta.reasoning_content;
            think.hidden = false;
            think.lastChild.textContent = thought;
          }
          if (delta.content) {
            answer += delta.content;
            body.innerHTML = render(answer);
          }
          follow(bot, was);
        }
      }
    }
  } catch (e) {
    if (e.name !== "AbortError") {
      bot.classList.add("error");
      body.innerHTML = render(answer) + `<div class="who">${L.failed}: ${esc(failure(e))}</div>`;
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
  if (answer) decorate(bot, answer);
  else if (mine === history) retry(bot, userDiv, () => ask(text, pics));
  if (answer && mine === history) Chats.save(history, modelName, OWN ? "own" : "ensemble");
}

$("form").addEventListener("submit", e => {
  e.preventDefault();
  const pics = pending;
  const text = $("input").value.trim() || (pics.length ? L.aboutPicture : "");
  if (!text || controller) return;
  $("input").value = "";
  $("input").style.height = "";
  pending = [];
  showTray();
  ask(text, pics);
});
$("attach").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", e => { addFiles([...e.target.files]); e.target.value = ""; });
$("input").addEventListener("paste", e => {
  const files = [...(e.clipboardData ? e.clipboardData.files : [])].filter(f => f.type.startsWith("image/"));
  if (SEE && files.length) { e.preventDefault(); addFiles(files); }
});
if (SEE) {
  document.addEventListener("dragover", e => { e.preventDefault(); document.body.classList.add("dropping"); });
  document.addEventListener("dragleave", e => { if (!e.relatedTarget) document.body.classList.remove("dropping"); });
  document.addEventListener("drop", e => {
    e.preventDefault();
    document.body.classList.remove("dropping");
    addFiles([...(e.dataTransfer ? e.dataTransfer.files : [])]);
  });
}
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
Voice.init({state: () => ({chat: Chats.id(), busy: controller !== null})});
Cadenza.init({
  state: () => ({chat: Chats.id(), messages: history, busy: controller !== null}),
  receive: m => {
    history.push(Object.assign({}, m, {model: m.model || modelName}));
    showBot(history[history.length - 1]);
    Chats.save(history, modelName, OWN ? "own" : "ensemble");
  },
});
fetch("/v1/models").then(r => r.json()).then(j => {
  const id = j && j.data && j.data[0] && j.data[0].id;
  if (id) { modelName = shortModel(id); $("model").textContent = modelName; $("model").title = id; }
}).catch(() => {});
$("input").focus();
</script>
</body>
</html>
"""


def page(own: bool, see: bool = False) -> str:
    """The page for a model that llama.cpp (``own`` False) or the own engine runs, with the saved chats.
    ``see``: the model was started with its picture reader (``up --see``), so pictures can be attached."""
    html = _PAGE.replace("__STYLE__", STYLE).replace("__PROSE__", chatpage.PROSE) \
        .replace("__OWN__", "true" if own else "false").replace("__SEE__", "true" if see and not own else "false") \
        .replace("__MAX_SIDE__", str(chatpage.MAX_SIDE))
    return voice.into(cadenza.into(web.into(chatstore.into(html))))


_PAGE = PAGE
PAGE = page(True)  # (the own engine's, as before)
