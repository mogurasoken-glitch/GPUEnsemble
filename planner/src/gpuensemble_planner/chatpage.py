"""The conductor mode's chat page (``GET /chat`` on the gateway).

One self-contained HTML page, no files to fetch: the app's "Open chat" opens
it in the browser. It talks to the gateway only:

* ``POST /v1/chat/completions`` with ``stream: true``: the answer as it is
  generated; the last chunk's ``x_conductor`` says who was asked.
* ``GET /conductor/status``: the team (shown at the top) and, while an
  answer is on its way, which agent works on what.

A drawing comes back from the drawing role as a ```svg block; the page shows
it as a picture (an ``<img>`` of the SVG, so a script in it does not run) with
a link to save it. Pictures the picture member makes come back as Markdown
images of ``/conductor/media/``; no other address becomes an image. Videos the
video member makes come the same way: a ``.webm`` or ``.mp4`` is shown as a ``<video>``
with controls, a ``.webp`` (animated) as an ``<img>``, an ``.avi`` (which
browsers do not play) as a link to save it.

Pictures the user adds (the 画像 button, pasting, or dropping files on the
page) are made smaller in the browser (at most ``MAX_SIDE`` pixels on the long
side, JPEG) and sent as OpenAI ``image_url`` parts of the user's message. Only
the latest message with pictures keeps them in the history it sends; older
ones become a note, so each question does not carry every picture again.
"""

MAX_SIDE = 1280  # pixels: llama.cpp's projectors read about this much, and the request stays small

PAGE = r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GPUEnsemble Chat</title>
<style>
:root {
  --ground: #201E24; --chrome: #18171B; --surface: #2B2830; --soft: #36323C; --line: #3B3742;
  --ink: #F2EDE6; --muted: #B5AEA6; --gold: #DDBA6C; --button: #D2AA55; --button-ink: #18171B;
  --good: #56C996; --bad: #F08A7E; --blue: #93A5F2; --purple: #BC9BE6;
}
* { box-sizing: border-box; }
html, body { margin: 0; height: 100%; background: var(--ground); color: var(--ink);
  font: 15px/1.6 "Segoe UI", "Yu Gothic UI", "Meiryo", system-ui, sans-serif; }
body { display: flex; flex-direction: column; }
header { background: var(--chrome); border-bottom: 1px solid var(--line); padding: 10px 16px; }
header h1 { margin: 0; font-size: 16px; font-weight: 600; }
header h1 span { color: var(--gold); }
#team { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
.chip { background: var(--surface); border: 1px solid var(--line); border-radius: 999px; padding: 2px 10px;
  font-size: 12px; color: var(--muted); white-space: nowrap; }
.chip b { color: var(--ink); font-weight: 600; }
.chip.conductor b { color: var(--gold); }
.chip.busy { border-color: var(--gold); color: var(--ink); }
.chip .dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: var(--muted);
  margin-right: 6px; vertical-align: 1px; }
.chip.busy .dot { background: var(--gold); animation: pulse 1s infinite alternate; }
@keyframes pulse { from { opacity: .35; } to { opacity: 1; } }
main { flex: 1; overflow-y: auto; padding: 16px; }
#log { max-width: 860px; margin: 0 auto; }
.msg { margin: 0 0 14px; padding: 10px 14px; border-radius: 10px; overflow-wrap: anywhere; }
.msg.user { background: var(--soft); margin-left: 15%; }
.msg.bot { background: var(--surface); border: 1px solid var(--line); margin-right: 5%; }
.msg.bot.error { border-color: var(--bad); }
.who { font-size: 12px; color: var(--muted); margin-top: 6px; }
.who b { color: var(--gold); font-weight: 600; }
.working { font-size: 12px; color: var(--gold); margin-top: 4px; }
pre { background: var(--chrome); border: 1px solid var(--line); border-radius: 8px; padding: 10px;
  overflow-x: auto; font: 13px/1.5 Consolas, "Cascadia Mono", monospace; }
code { font-family: Consolas, "Cascadia Mono", monospace; background: var(--chrome); padding: 0 4px; border-radius: 4px; }
pre code { background: none; padding: 0; }
.drawing { background: #fff; border-radius: 8px; padding: 8px; margin: 8px 0; text-align: center; }
.drawing img { max-width: 100%; max-height: 60vh; height: auto; }
.save { font-size: 12px; color: var(--blue); }
.picture { margin: 8px 0; }
.picture img, .picture video { max-width: 100%; max-height: 70vh; border-radius: 8px; display: block; }
.thumbs { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
.thumbs img { height: 96px; max-width: 160px; object-fit: cover; border-radius: 6px; border: 1px solid var(--line); }
#tray { max-width: 860px; margin: 0 auto 8px; display: flex; flex-wrap: wrap; gap: 6px; }
#tray:empty { display: none; }
#tray .thumb { position: relative; }
#tray img { height: 64px; max-width: 120px; object-fit: cover; border-radius: 6px; border: 1px solid var(--line); display: block; }
#tray .thumb button { position: absolute; top: -6px; right: -6px; padding: 0; width: 20px; height: 20px; font-size: 12px;
  line-height: 20px; background: var(--soft); color: var(--ink); border: 1px solid var(--line); }
body.dropping main { outline: 2px dashed var(--gold); outline-offset: -8px; }
footer { background: var(--chrome); border-top: 1px solid var(--line); padding: 10px 16px; }
#form { max-width: 860px; margin: 0 auto; display: flex; gap: 8px; align-items: flex-end; }
textarea { flex: 1; resize: none; min-height: 44px; max-height: 200px; background: var(--surface); color: var(--ink);
  border: 1px solid var(--line); border-radius: 8px; padding: 10px; font: inherit; }
textarea:focus { outline: none; border-color: var(--gold); }
button { background: var(--button); color: var(--button-ink); border: 0; border-radius: 999px; padding: 10px 18px;
  font: inherit; font-weight: 600; cursor: pointer; }
button.ghost { background: transparent; color: var(--muted); border: 1px solid var(--line); }
button:disabled { opacity: .5; cursor: default; }
.hint { max-width: 860px; margin: 6px auto 0; font-size: 12px; color: var(--muted); }
@media (max-width: 600px) { .msg.user { margin-left: 0; } .msg.bot { margin-right: 0; } }
</style>
</head>
<body>
<header>
  <h1>GPUEnsemble <span id="mode"></span></h1>
  <div id="team"></div>
</header>
<main><div id="log"></div></main>
<footer>
  <div id="tray"></div>
  <form id="form">
    <button type="button" id="attach" class="ghost"></button>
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
const L = JA ? {
  mode: "コンチェルトモード", send: "送信", stop: "止める", clear: "新しい会話",
  hint: "Enter で送信、Shift+Enter で改行。指揮者が担当に振り分けます。図面は SVG で表示し、画像係・動画係がいれば絵や動画も作ります。画像は「画像」ボタン、貼り付け、ドロップで添えられます。",
  attach: "画像", remove: "外す", sees: "画像を読む", picturesNote: "枚の画像",
  placeholder: "質問や頼みたいことを書いてください",
  self: "指揮者が自分で答えました", handed: "に任せました", asked: "に頼みました", working: "が作業中", sep: "",
  save: "SVG を保存", savePicture: "画像を保存", saveVideo: "動画を保存", failed: "答えられませんでした", loading: "チームを読み込み中…", conductor: "指揮者",
  roles: {code: "コード", reasoning: "推論・計算", general: "一般", drawing: "図面", image: "画像", video: "動画"},
} : {
  mode: "Concerto mode", send: "Send", stop: "Stop", clear: "New chat",
  hint: "Enter sends, Shift+Enter adds a line. The conductor hands work to the agents; drawings show as SVG. "
        + "Add pictures with the Picture button, by pasting or by dropping them here.",
  attach: "Picture", remove: "Remove", sees: "reads pictures", picturesNote: " picture(s)",
  placeholder: "Ask anything",
  self: "The conductor answered by itself", handed: "answered it", asked: "were asked", working: " is working on", sep: " ",
  save: "Save SVG", savePicture: "Save picture", saveVideo: "Save video", failed: "No answer", loading: "Reading the team…", conductor: "Conductor",
  roles: {code: "Code", reasoning: "Reasoning", general: "General", drawing: "Drawing", image: "Pictures", video: "Video"},
};
const $ = id => document.getElementById(id);
$("mode").textContent = L.mode;
$("send").textContent = L.send;
$("stop").textContent = L.stop;
$("hint").textContent = L.hint;
$("attach").textContent = L.attach;
$("input").placeholder = L.placeholder;

let members = [];
const history = [];
let controller = null;
let pending = [];  // data: URLs of the pictures to send with the next message
const MAX_SIDE = __MAX_SIDE__;

// A picture the user adds, made smaller in the browser: JPEG, at most MAX_SIDE on its long side.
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
// What is sent: only the latest user message with pictures keeps them; older ones become a note.
function outgoing() {
  let last = -1;
  history.forEach((m, i) => { if (Array.isArray(m.content)) last = i; });
  return history.map((m, i) => {
    if (!Array.isArray(m.content) || i === last) return m;
    const text = m.content.filter(p => p.type === "text").map(p => p.text).join(" ");
    const n = m.content.filter(p => p.type === "image_url").length;
    return {role: m.role, content: `[${n}${L.picturesNote}] ${text}`};
  });
}

function esc(s) {
  return s.replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
}
function roleName(m) {
  if (m.conductor) return L.conductor;
  const key = (m.role_key || "").toLowerCase();
  return L.roles[key] || m.role || m.name;
}
function nameOf(agent) {
  const m = members.find(x => x.name === agent);
  return m ? roleName(m) : agent;
}

// A picture or video the team made, with a link to save it: webm and mp4 play here, an animated webp is an image,
// avi (which browsers do not play) is only the link.
function media(alt, src, ext) {
  const save = ext === "png" ? L.savePicture : L.saveVideo;
  const shown = ext === "webm" || ext === "mp4" ? `<video controls loop playsinline title="${alt}" src="${src}"></video>`
              : ext === "avi" ? "" : `<img alt="${alt}" title="${alt}" src="${src}">`;
  return (shown ? `<div class="picture">${shown}</div>` : "") + `<a class="save" download href="${src}">${save}</a>`;
}

// Markdown, the little of it the models use: code blocks, ```svg drawings, the team's pictures, inline code, bold.
function render(text) {
  const parts = text.split(/```/);
  let html = "";
  parts.forEach((part, i) => {
    if (i % 2 === 0) {
      // pictures the team made: only the gateway's own /conductor/media/ addresses become images
      html += esc(part).replace(/!\[([^\]\n]*)\]\((\/conductor\/media\/[0-9]{8}-[0-9]{6}-[0-9a-f]{8}\.(png|mp4|webm|webp|avi))\)/g,
                                (all, alt, src, ext) => media(alt, src, ext))
                       .replace(/`([^`\n]+)`/g, "<code>$1</code>")
                       .replace(/\*\*([^*\n]+)\*\*/g, "<b>$1</b>").replace(/\n/g, "<br>");
      return;
    }
    const nl = part.indexOf("\n");
    const lang = (nl >= 0 ? part.slice(0, nl) : "").trim().toLowerCase();
    const body = nl >= 0 ? part.slice(nl + 1) : part;
    const done = i < parts.length - 1;  // a closed block
    if (done && (lang === "svg" || (lang === "xml" && body.includes("<svg")))) {
      // A shape with a stroke and no fill would be painted black (SVG's default): the models draw
      // walls as outlined rects and forget fill="none" (the E5, 2026-11-26).
      const svg = body.replace(/<(rect|polygon|path|circle|ellipse)\b([^>]*?)(\/?)>/gi, (all, tag, attrs, end) =>
        /\bstroke\s*=/.test(attrs) && !/\bfill\s*=|fill\s*:/.test(attrs) ? `<${tag}${attrs} fill="none"${end}>` : all);
      const url = "data:image/svg+xml;base64," + btoa(unescape(encodeURIComponent(svg)));
      html += `<div class="drawing"><img alt="drawing" src="${url}"></div>` +
              `<a class="save" download="drawing.svg" href="${url}">${L.save}</a>`;
    } else {
      html += `<pre><code>${esc(body)}</code></pre>`;
    }
  });
  return html;
}

function add(cls, html) {
  const div = document.createElement("div");
  div.className = "msg " + cls;
  div.innerHTML = html;
  $("log").appendChild(div);
  div.scrollIntoView({block: "end"});
  return div;
}

function showTeam(status) {
  members = (status.members || []).map(m => Object.assign({}, m, {role_key: m.role_key || m.role}));
  const busy = new Set((status.active || []).map(t => t.agent));
  $("team").innerHTML = members.map(m =>
    `<span class="chip${m.conductor ? " conductor" : ""}${busy.has(m.name) ? " busy" : ""}">` +
    `<span class="dot"></span><b>${esc(roleName(m))}</b> ${esc(m.model)} · ${esc(m.gpu)}` +
    (m.see ? ` · ${L.sees}` : "") + `</span>`).join("")
    || `<span class="chip">${L.loading}</span>`;
  return status;
}

async function status() {
  try {
    const r = await fetch("/conductor/status", {cache: "no-store"});
    return showTeam(await r.json());
  } catch (e) { return null; }
}

async function ask(text, pics) {
  pics = pics || [];
  history.push({role: "user", content: pics.length
    ? [{type: "text", text}, ...pics.map(url => ({type: "image_url", image_url: {url}}))] : text});
  const mine = add("user", render(text));
  if (pics.length) {
    const thumbs = document.createElement("div");
    thumbs.className = "thumbs";
    for (const url of pics) {
      const img = document.createElement("img");
      img.src = url;  // a data: URL the page made itself
      thumbs.appendChild(img);
    }
    mine.appendChild(thumbs);
  }
  const bot = add("bot", "");
  const body = document.createElement("div");
  const working = document.createElement("div");
  working.className = "working";
  bot.append(body, working);
  let answer = "", info = null;
  controller = new AbortController();
  $("send").disabled = true;
  $("stop").hidden = false;
  const poll = setInterval(async () => {
    const s = await status();
    const active = (s && s.active) || [];
    working.textContent = active.map(t => `${nameOf(t.agent)}${L.working}` + (t.progress ? ` (${t.progress})` : "") +
                                          `: ${t.task.slice(0, 60)}`).join(" / ");
  }, 1000);
  try {
    const r = await fetch("/v1/chat/completions", {
      method: "POST", headers: {"Content-Type": "application/json"}, signal: controller.signal,
      body: JSON.stringify({messages: outgoing(), stream: true}),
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
          if (chunk.x_conductor) info = chunk.x_conductor;
          const delta = (chunk.choices && chunk.choices[0] && chunk.choices[0].delta) || {};
          if (delta.content) {
            answer += delta.content;
            body.innerHTML = render(answer);
            bot.scrollIntoView({block: "end"});
          }
        }
      }
    }
    history.push({role: "assistant", content: answer});
  } catch (e) {
    if (e.name !== "AbortError") {
      bot.classList.add("error");
      body.innerHTML = render(answer) + `<div class="who">${L.failed}: ${esc(String(e.message || e))}</div>`;
    }
    if (answer) history.push({role: "assistant", content: answer});
  } finally {
    clearInterval(poll);
    working.textContent = "";
    controller = null;
    $("send").disabled = false;
    $("stop").hidden = true;
    status();
  }
  if (info) {
    const who = document.createElement("div");
    who.className = "who";
    const asked = (info.asked || []).map(a => a.agent);
    const secs = info.seconds ? ` (${info.seconds.toFixed(1)} s)` : "";
    if (info.handed_to) who.innerHTML = `<b>${esc(nameOf(info.handed_to))}</b>${L.sep}${L.handed}${secs}`;
    else if (asked.length) who.innerHTML = `<b>${asked.map(a => esc(nameOf(a))).join(JA ? "、" : ", ")}</b>${L.sep}${L.asked}${secs}`;
    else who.textContent = L.self + secs;
    bot.appendChild(who);
  }
}

$("form").addEventListener("submit", e => {
  e.preventDefault();
  const pics = pending;
  const text = $("input").value.trim() || (pics.length ? (JA ? "この画像について教えてください。" : "Tell me about this picture.") : "");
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
  if (files.length) { e.preventDefault(); addFiles(files); }
});
document.addEventListener("dragover", e => { e.preventDefault(); document.body.classList.add("dropping"); });
document.addEventListener("dragleave", e => { if (!e.relatedTarget) document.body.classList.remove("dropping"); });
document.addEventListener("drop", e => {
  e.preventDefault();
  document.body.classList.remove("dropping");
  addFiles([...(e.dataTransfer ? e.dataTransfer.files : [])]);
});
$("input").addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("form").requestSubmit(); }
});
$("input").addEventListener("input", e => {
  e.target.style.height = "";
  e.target.style.height = Math.min(e.target.scrollHeight, 200) + "px";
});
$("stop").addEventListener("click", () => controller && controller.abort());
status();
setInterval(() => { if (!controller) status(); }, 5000);
$("input").focus();
</script>
</body>
</html>
""".replace("__MAX_SIDE__", str(MAX_SIDE))
