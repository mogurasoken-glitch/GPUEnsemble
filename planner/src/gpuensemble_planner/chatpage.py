"""The conductor mode's chat page (``GET /chat`` on the gateway).

One self-contained HTML page, no files to fetch: the app's "Open chat" opens
it in the browser. It talks to the gateway only:

* ``POST /v1/chat/completions`` with ``stream: true``: the answer as it is
  generated; the last chunk's ``x_conductor`` says who was asked.
* ``GET /conductor/status``: the team (shown at the top) and, while an
  answer is on its way, which agent works on what.

* ``/gpuensemble/chats`` (``chatstore``): each conversation is saved on this PC
  after every turn and listed at the side, so it can be opened again, also after
  another model or mode was started.

A drawing comes back from the drawing role as a ```svg block; the page shows
it as a picture (an ``<img>`` of the SVG, so a script in it does not run) with
a link to save it. Pictures the picture member makes come back as Markdown
images of ``/conductor/media/``; no other address becomes an image. Videos the
video member makes come the same way: a ``.webm`` or ``.mp4`` is shown as a ``<video>``
with controls, a ``.webp`` (animated) as an ``<img>``, an ``.avi`` (which
browsers do not play) as a link to save it.

Pictures the user adds (the 画像・動画 button, pasting, or dropping files on the
page) are made smaller in the browser (at most ``MAX_SIDE`` pixels on the long
side, JPEG) and sent as OpenAI ``image_url`` parts of the user's message. Only
the latest message with pictures keeps them in the history it sends; older
ones become a note, so each question does not carry every picture again.

A video the user adds (one per message) is not sent: the browser plays it and
takes ``FRAMES_MIN`` to ``FRAMES_MAX`` frames out of it (one every
``FRAME_EVERY`` seconds, spread over the whole video, the last one its final
frame), at most ``FRAME_SIDE`` pixels on the long side and the final frame at
``MAX_SIDE``, since a video member starts the next clip from it. They go after
the message's pictures, with what they are (name, length, size, the second of
each frame) under the message's ``x_video`` key, which the gateway turns into a
note for the models (``conductor.with_video_notes``). So nothing is installed
for it (no ffmpeg), any length works, and a video the browser cannot play (an
mp4 or webm plays in Edge and Chrome) is refused with a word. The saved chat
keeps the frames and the note, not the video itself: the video plays in the
page while it stays open, and after that the frames are shown.
"""

from . import chatstore, web

MAX_SIDE = 1280  # pixels: llama.cpp's projectors read about this much, and the request stays small
# A video's frames: a conductor may run with 8192 tokens of context, and a 640-pixel frame costs a Qwen-VL
# projector about 250 tokens (Gemma's about 260 whatever the size).
FRAME_SIDE = 640
FRAMES_MIN, FRAMES_MAX, FRAME_EVERY = 4, 8, 2  # frames, frames, seconds

PROSE = r"""// Markdown's block parts the models use in answers (gpt-oss likes tables), on text already escaped and with its
// inline marks done: tables, headings, lists, rules, and <br> written inside a table cell; other lines are kept
// with line breaks.
function prose(h) {
  const lines = h.replace(/&lt;br\s*\/?&gt;/gi, "<br>").split("\n");
  const row = l => /^\s*\|.*\|\s*$/.test(l);
  const rule = l => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(l);
  const cells = l => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map(c => c.trim());
  const out = [];
  for (let i = 0; i < lines.length; ) {
    const l = lines[i];
    let m;
    if (row(l) && i + 1 < lines.length && rule(lines[i + 1])) {
      const head = cells(l);
      const body = [];
      for (i += 2; i < lines.length && row(lines[i]); i++) body.push(cells(lines[i]));
      out.push({block: `<div class="table"><table><thead><tr>${head.map(c => `<th>${c}</th>`).join("")}</tr></thead>` +
        `<tbody>${body.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`});
      continue;
    }
    if ((m = /^#{1,6}\s+(.*)$/.exec(l))) out.push({block: `<div class="h">${m[1]}</div>`});
    else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)) out.push({block: "<hr>"});
    else if ((m = /^(\s*)[-*+]\s+(.*)$/.exec(l))) out.push({line: "&nbsp;".repeat(m[1].length) + "• " + m[2]});
    else out.push({line: l});
    i++;
  }
  return out.map((o, k) => o.block || (o.line + (k + 1 < out.length && !out[k + 1].block ? "<br>" : ""))).join("");
}
"""

_PAGE = r"""<!doctype html>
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
header h1 { margin: 0; font-size: 16px; font-weight: 600; flex: 1; }
.headrow { display: flex; align-items: center; gap: 12px; }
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
.msg .table { overflow-x: auto; margin: 6px 0; }
.msg table { border-collapse: collapse; }
.msg th, .msg td { border: 1px solid var(--line); padding: 3px 8px; text-align: left; vertical-align: top; }
.msg th { background: var(--chrome); }
.msg .h { font-weight: 600; margin: 8px 0 2px; }
.msg hr { border: 0; border-top: 1px solid var(--line); margin: 8px 0; }
.drawing { background: #fff; border-radius: 8px; padding: 8px; margin: 8px 0; text-align: center; }
.drawing img { max-width: 100%; max-height: 60vh; height: auto; }
.save { font-size: 12px; color: var(--blue); }
.picture { margin: 8px 0; }
.picture img, .picture video { max-width: 100%; max-height: 70vh; border-radius: 8px; display: block; }
.thumbs { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
.thumbs video { height: 160px; max-width: 100%; border-radius: 6px; border: 1px solid var(--line); }
.vidtag { font-size: 12px; color: var(--muted); margin-top: 6px; }
#tray .vidtag { margin: 0; align-self: center; }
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
  <div class="headrow">
    <button type="button" id="chatsToggle" class="ghost"></button>
    <h1>GPUEnsemble <span id="mode"></span></h1>
    <button type="button" id="clear" class="ghost"></button>
  </div>
  <div id="team"></div>
</header>
<main><div id="log"></div></main>
<footer>
  <div id="tray"></div>
  <form id="form">
    <button type="button" id="attach" class="ghost"></button>
    <input type="file" id="file" accept="image/*,video/*" multiple hidden>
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
  hint: "Enter で送信、Shift+Enter で改行。指揮者が担当に振り分けます。図面は SVG で表示し、画像係・動画係がいれば絵や動画も作ります。画像や動画は「画像・動画」ボタン、貼り付け、ドロップで添えられます（動画はコマを抜き出して見せます）。",
  attach: "画像・動画", remove: "外す", sees: "画像を読む", picturesNote: "枚の画像",
  video: (name, secs, n) => `動画 ${name}（${secs} 秒）から ${n} コマ`, videoReading: "動画からコマを取り出しています…",
  videoFailed: "この動画はブラウザで再生できないため添えられません（mp4・webm なら読めます）",
  aboutVideo: "この動画について教えてください。", aboutPicture: "この画像について教えてください。",
  placeholder: "質問や頼みたいことを書いてください",
  self: "指揮者が自分で答えました", handed: "に任せました", asked: "に頼みました", working: "が作業中", sep: "",
  save: "SVG を保存", savePicture: "画像を保存", saveVideo: "動画を保存", failed: "答えられませんでした", loading: "チームを読み込み中…", conductor: "指揮者",
  roles: {code: "コード", reasoning: "推論・計算", general: "一般", drawing: "図面", image: "画像", video: "動画"},
} : {
  mode: "Concerto mode", send: "Send", stop: "Stop", clear: "New chat",
  hint: "Enter sends, Shift+Enter adds a line. The conductor hands work to the agents; drawings show as SVG. "
        + "Add pictures or a video with the Picture/Video button, by pasting or by dropping them here "
        + "(a video is shown to the models as frames).",
  attach: "Picture/Video", remove: "Remove", sees: "reads pictures", picturesNote: " picture(s)",
  video: (name, secs, n) => `Video ${name} (${secs} s), ${n} frames`, videoReading: "Taking frames out of the video…",
  videoFailed: "This video cannot be played by the browser, so it was not added (mp4 and webm can be)",
  aboutVideo: "Tell me about this video.", aboutPicture: "Tell me about this picture.",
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
$("clear").textContent = L.clear;
$("input").placeholder = L.placeholder;

let members = [];
// The conversation as it is saved (chatstore): {role, content (text), pictures? (data: URLs), info?, model?}.
let history = [];
let controller = null;
let pending = [];  // data: URLs of the pictures to send with the next message
let pendingVideo = null;  // the video to send with it: {name, seconds, width, height, times, frames, src}
let reading = 0;  // videos whose frames are being taken out
const playing = new WeakMap();  // a message of this page's session -> its video (an object URL), not saved
const MAX_SIDE = __MAX_SIDE__;
const FRAME_SIDE = __FRAME_SIDE__, FRAMES_MIN = __FRAMES_MIN__, FRAMES_MAX = __FRAMES_MAX__, FRAME_EVERY = __FRAME_EVERY__;

// A drawable (picture or video frame) as a JPEG, at most ``side`` on its long side.
function toJpeg(source, w, h, side) {
  const k = Math.min(1, side / Math.max(w, h));
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(w * k));
  c.height = Math.max(1, Math.round(h * k));
  const g = c.getContext("2d");
  g.fillStyle = "#fff";
  g.fillRect(0, 0, c.width, c.height);
  g.drawImage(source, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.9);
}
// Waits for one event of ``el`` (rejects on "error" or after ``ms``).
function once(el, name, ms) {
  return new Promise((resolve, reject) => {
    const done = ok => { clearTimeout(timer); el.removeEventListener(name, good); el.removeEventListener("error", bad); ok(); };
    const good = () => done(resolve);
    const bad = () => done(() => reject(new Error("the video cannot be read")));
    const timer = setTimeout(() => done(() => reject(new Error("the video did not answer"))), ms);
    el.addEventListener(name, good);
    el.addEventListener("error", bad);
  });
}
// Which seconds of a video of ``duration`` seconds become frames: spread over all of it, the last its final frame.
function frameTimes(duration) {
  const n = Math.max(FRAMES_MIN, Math.min(FRAMES_MAX, Math.ceil(duration / FRAME_EVERY)));
  const end = Math.max(0, duration - Math.min(0.1, duration / 20));  // the very end is often no frame at all
  return Array.from({length: n}, (_, i) => Math.round((n > 1 ? end * i / (n - 1) : 0) * 100) / 100);
}
// A video the user adds: its frames, taken out in the browser (nothing is sent but them).
async function videoFrames(file) {
  const src = URL.createObjectURL(file);
  const v = document.createElement("video");
  v.muted = true;
  v.preload = "auto";
  v.playsInline = true;
  try {
    v.src = src;
    await once(v, "loadeddata", 20000);
    if (!isFinite(v.duration)) {  // a recorded webm says how long it is only once played to its end
      v.currentTime = 1e9;
      await once(v, "seeked", 20000);
    }
    const duration = isFinite(v.duration) ? v.duration : v.currentTime;
    if (!v.videoWidth || !(duration > 0)) throw new Error("no picture in the video");
    const times = frameTimes(duration);
    const frames = [];
    for (let i = 0; i < times.length; i++) {
      v.currentTime = times[i];
      await once(v, "seeked", 20000);
      frames.push(toJpeg(v, v.videoWidth, v.videoHeight, i === times.length - 1 ? MAX_SIDE : FRAME_SIDE));
    }
    return {name: file.name || "video", seconds: Math.round(duration * 10) / 10, width: v.videoWidth,
            height: v.videoHeight, times, frames, src};
  } catch (e) {
    URL.revokeObjectURL(src);
    throw e;
  } finally {
    v.removeAttribute("src");
    v.load();
  }
}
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
    if (f.type.startsWith("video/")) {
      reading++;
      showTray();
      try {
        const v = await videoFrames(f);
        if (pendingVideo) URL.revokeObjectURL(pendingVideo.src);
        pendingVideo = v;  // one video per message: a second one takes the place of the first
        $("hint").textContent = L.hint;
      } catch (e) {
        $("hint").textContent = `${L.videoFailed}: ${f.name}`;
      } finally {
        reading--;
      }
      continue;
    }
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
  if (pendingVideo) {
    const v = pendingVideo;
    const t = document.createElement("div");
    t.className = "thumb";
    const img = document.createElement("img");
    img.src = v.frames[0];
    const x = document.createElement("button");
    x.type = "button";
    x.textContent = "×";
    x.title = L.remove;
    x.onclick = () => { URL.revokeObjectURL(v.src); pendingVideo = null; showTray(); };
    t.append(img, x);
    const tag = document.createElement("div");
    tag.className = "vidtag";
    tag.textContent = L.video(v.name, v.seconds, v.frames.length);
    tray.append(t, tag);
  }
  if (reading) {
    const tag = document.createElement("div");
    tag.className = "vidtag";
    tag.textContent = L.videoReading;
    tray.appendChild(tag);
  }
}
// What is sent: only the latest user message with pictures keeps them; older ones become a note. A video's
// frames are among its pictures (the last ones); what they are goes as x_video, for the gateway.
function outgoing() {
  let last = -1;
  history.forEach((m, i) => { if ((m.pictures || []).length) last = i; });
  return history.map((m, i) => {
    const pics = m.pictures || [];
    const text = m.content || "";
    const video = m.video ? {x_video: m.video} : {};
    if (!pics.length) return Object.assign({role: m.role, content: text}, video);
    if (i === last) return Object.assign({role: m.role, content: [{type: "text", text}, ...pics.map(url => ({type: "image_url", image_url: {url}}))]}, video);
    return Object.assign({role: m.role, content: `[${pics.length}${L.picturesNote}] ${text}`}, video);
  });
}
function conductorModel() {
  const c = members.find(m => m.conductor);
  return c ? c.model : "";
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
  if (agent === "web") return JA ? "ネット検索" : "Web search";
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

__PROSE__// Markdown, the little of it the models use: code blocks, ```svg drawings, the team's pictures, inline code, bold.
function render(text) {
  const parts = text.split(/```/);
  let html = "";
  parts.forEach((part, i) => {
    if (i % 2 === 0) {
      // pictures the team made: only the gateway's own /conductor/media/ addresses become images
      html += prose(esc(part).replace(/!\[([^\]\n]*)\]\((\/conductor\/media\/[0-9]{8}-[0-9]{6}-[0-9a-f]{8}\.(png|mp4|webm|webp|avi))\)/g,
                                (all, alt, src, ext) => media(alt, src, ext))
                       .replace(/`([^`\n]+)`/g, "<code>$1</code>")
                       .replace(/\*\*([^*\n]+)\*\*/g, "<b>$1</b>"));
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

async function ask(text, pics, video) {
  pics = pics || [];
  const asked = Object.assign({role: "user", content: text}, pics.length ? {pictures: pics} : {});
  if (video) {
    // what is saved of the video: what it is and how many of the pictures are its frames (the last ones)
    asked.video = {name: video.name, seconds: video.seconds, width: video.width, height: video.height,
                   times: video.times, frames: video.frames.length};
    playing.set(asked, video.src);
  }
  history.push(asked);
  showUser(asked);
  const mine = history;  // another conversation opened meanwhile is not written into
  const bot = add("bot", "");
  const body = document.createElement("div");
  const working = document.createElement("div");
  working.className = "working";
  bot.append(body, working);
  let answer = "", info = null;
  Web.begin();
  const webOn = Web.field();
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
          if (chunk.x_web) { Web.event(chunk.x_web, bot); continue; }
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
  } catch (e) {
    if (e.name !== "AbortError") {
      bot.classList.add("error");
      body.innerHTML = render(answer) + `<div class="who">${L.failed}: ${esc(String(e.message || e))}</div>`;
    }
  } finally {
    clearInterval(poll);
    working.textContent = "";
    controller = null;
    $("send").disabled = false;
    $("stop").hidden = true;
    status();
  }
  const sources = Web.used();
  if (sources.length && mine === history) Web.show(bot, sources);
  if (answer) {
    // who answered, by role name: the team may be another one when the chat is opened again
    const said = info ? whoText(info) : null;
    mine.push(Object.assign({role: "assistant", content: answer, model: conductorModel()}, said ? {who: said} : {},
                            sources.length ? {web: sources} : {}));
  } else if (mine[mine.length - 1] && mine[mine.length - 1].role === "user") {
    mine.pop();  // the question got no answer: it is not part of the conversation
  }
  if (info && mine === history) bot.appendChild(whoLine(whoText(info)));
  if (answer && mine === history) Chats.save(history, conductorModel(), "concerto");
}

// Who answered, as {names, how, secs}: names are role names, so they read the same when the team changed.
function whoText(info) {
  const asked = (info.asked || []).map(a => a.agent);
  const secs = info.seconds ? ` (${info.seconds.toFixed(1)} s)` : "";
  if (info.handed_to) return {names: [nameOf(info.handed_to)], how: "handed", secs};
  if (asked.length) return {names: asked.map(nameOf), how: "asked", secs};
  return {names: [], how: "self", secs};
}
function whoLine(w) {
  const who = document.createElement("div");
  who.className = "who";
  if (!w.names || !w.names.length || w.how === "self") who.textContent = L.self + (w.secs || "");
  else who.innerHTML = `<b>${w.names.map(esc).join(JA ? "、" : ", ")}</b>${L.sep}${w.how === "handed" ? L.handed : L.asked}${w.secs || ""}`;
  return who;
}
function showUser(m) {
  const div = add("user", render(m.content || ""));
  const pics = (m.pictures || []).filter(url => /^data:image\//.test(url));  // only pictures the page made
  const v = m.video && typeof m.video === "object" ? m.video : null;
  if (v) {
    const tag = document.createElement("div");
    tag.className = "vidtag";
    tag.textContent = "🎞 " + L.video(String(v.name || ""), Number(v.seconds) || 0, Number(v.frames) || 0);
    div.appendChild(tag);
    const src = playing.get(m);  // the video itself, while this page stays open
    if (src) {
      const thumbs = document.createElement("div");
      thumbs.className = "thumbs";
      const video = document.createElement("video");
      video.controls = true;
      video.playsInline = true;
      video.src = src;
      thumbs.appendChild(video);
      div.appendChild(thumbs);
    }
  }
  if (pics.length) {
    const thumbs = document.createElement("div");
    thumbs.className = "thumbs";
    for (const url of pics) {
      const img = document.createElement("img");
      img.src = url;
      thumbs.appendChild(img);
    }
    div.appendChild(thumbs);
  }
}
function showBot(m) {
  const bot = add("bot", render(m.content || ""));
  Web.show(bot, m.web);
  if (m.who) bot.appendChild(whoLine(m.who));
  else if (m.model) {
    const who = document.createElement("div");
    who.className = "who";
    who.textContent = [m.model, m.speed].filter(Boolean).join(" · ");
    bot.appendChild(who);
  }
}

$("form").addEventListener("submit", e => {
  e.preventDefault();
  if (reading) return;  // a video's frames are still being taken out
  const video = pendingVideo;
  const pics = video ? pending.concat(video.frames) : pending;  // the frames last: the final frame is the latest picture
  const text = $("input").value.trim() || (video ? L.aboutVideo : pics.length ? L.aboutPicture : "");
  if (!text || controller) return;
  $("input").value = "";
  $("input").style.height = "";
  pending = [];
  pendingVideo = null;
  showTray();
  ask(text, pics, video);
});
$("attach").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", e => { addFiles([...e.target.files]); e.target.value = ""; });
$("input").addEventListener("paste", e => {
  const files = [...(e.clipboardData ? e.clipboardData.files : [])]
    .filter(f => f.type.startsWith("image/") || f.type.startsWith("video/"));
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
status();
setInterval(() => { if (!controller) status(); }, 5000);
$("input").focus();
</script>
</body>
</html>
""".replace("__MAX_SIDE__", str(MAX_SIDE)).replace("__FRAME_SIDE__", str(FRAME_SIDE)) \
    .replace("__FRAMES_MIN__", str(FRAMES_MIN)).replace("__FRAMES_MAX__", str(FRAMES_MAX)) \
    .replace("__FRAME_EVERY__", str(FRAME_EVERY))

_PAGE = _PAGE.replace("__PROSE__", PROSE)
PAGE = web.into(chatstore.into(_PAGE))
