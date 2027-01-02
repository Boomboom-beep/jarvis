"use strict";
// Everything from the model or a command is put on the page as text nodes, never as HTML.
const $ = id => document.getElementById(id);
const log = $("log"), box = $("text"), status = $("status");

const fromAddress = new URLSearchParams(location.hash.slice(1)).get("key");
if (fromAddress) {
  sessionStorage.setItem("key", fromAddress);
  history.replaceState(null, "", "/");              // keep the key off the screen
}
const key = sessionStorage.getItem("key") || "";

let next = 0, epoch = 0, busy = false, output = null, live = false, problem = "";
let player = null, recording = null, transcribing = false;
let listener = null, awake = false, speaking = 0, voiceRun = 0, making = Promise.resolve(), playing = Promise.resolve();
let reply = null, follow = false, muted = false;   // muted: Esc silences the rest of this answer
const unfinished = new Set();                        // answers still being revealed

async function api(path, body, type = "application/json") {
  const options = { headers: { "X-Jarvis-Key": key } };
  if (body !== undefined) {
    options.method = "POST";
    options.headers["Content-Type"] = type;
    options.body = type === "application/json" ? JSON.stringify(body) : body;
  }
  const response = await fetch(path, options);
  if (!response.ok) {
    const error = new Error((await response.json().catch(() => ({}))).error || `Error ${response.status}`);
    error.status = response.status;
    throw error;
  }
  return response;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// ---- Markdown in answers, built element by element, so nothing in an answer is ever read as HTML
const EMPHASIS = new RegExp("(`+)(?<code>[^`\\n]+)\\1"
  + "|(?<![\\p{L}\\p{N}_*/\\\\])(?<stars>\\*{1,3})(?=[^\\s*/\\\\])(?!(?<!\\*\\*)\\.)"     // not paths or globs
  + "(?<starred>[^\\n]*?[^\\s*/\\\\])\\k<stars>(?![\\p{L}\\p{N}_*/\\\\])"
  + "|(?<![\\p{L}\\p{N}_])(?<lines>_)(?=[^\\s_])(?<lined>[^\\n]*?[^\\s_])_(?![\\p{L}\\p{N}_])"             // not __init__
  + "|~~(?=\\S)(?<struck>[^\\n]*?\\S)~~"
  + "|\\[(?<label>[^\\]\\n]+)\\]\\((?<url>https?://[^\\s()]+(?:\\([^\\s()]*\\)[^\\s()]*)*)\\)", "u");

function inline(node, text) {
  for (let found; (found = EMPHASIS.exec(text)); text = text.slice(found.index + found[0].length)) {
    node.append(text.slice(0, found.index));
    const { code, stars, starred, lines, lined, struck, label, url } = found.groups;
    if (code !== undefined) node.append(element("code", "", code));
    else if (url !== undefined) {
      const link = element("a");
      inline(link, label);
      link.href = url;
      link.title = url;
      link.target = "_blank";
      link.rel = "noreferrer";
      node.append(link);
      try {                                            // say where it really goes
        const { host } = new URL(url);
        if (label !== url && label !== host) node.append(` (${host})`);     // "mybank.com" contains "bank.co"
      } catch { /* not a real address: the title still shows it */ }
    } else {
      const mark = stars || lines;
      const outer = element(!mark ? "del" : mark.length === 1 ? "em" : "strong");
      const inner = mark && mark.length === 3 ? outer.appendChild(element("em")) : outer;
      inline(inner, struck ?? starred ?? lined);
      node.append(outer);
    }
  }
  node.append(text);
}

const FENCE = /^\s*```(?!.*```)/;                    // ```ls``` on one line is not the start of a block
function markdown(node, text) {
  node.textContent = "";
  let paragraph = null, list = null, code = null;
  for (const line of text.split("\n")) {
    if (code) {
      if (FENCE.test(line)) code = null;
      else code.append((code.textContent ? "\n" : "") + line);
      continue;
    }
    const heading = line.match(/^#{1,6}\s+(.*)/), item = line.match(/^\s*(?:([-*+])|(\d{1,9})[.)])\s+(.*)/);
    const quote = line.match(/^>(?!\s*[\d=])\s?(.*)/);          // "> 5 GB" means more than
    if (item) {
      const tag = item[1] ? "ul" : "ol";
      if (!list || list.localName !== tag) {
        list = node.appendChild(element(tag));
        if (item[2]) list.start = Number(item[2]);
      }
      const entry = list.appendChild(element("li"));
      if (item[2]) entry.value = Number(item[2]);        // as written, never renumbered
      inline(entry, item[3]);
      paragraph = null;
      continue;
    }
    list = null;
    if (FENCE.test(line)) { code = node.appendChild(element("pre")); paragraph = null; }
    else if (heading || quote) {
      inline(node.appendChild(element(heading ? "h3" : "blockquote")), (heading || quote)[1]);
      paragraph = null;
    } else if (!line.trim()) paragraph = null;
    else {
      if (paragraph) paragraph.append("\n");
      else paragraph = node.appendChild(element("p"));
      inline(paragraph, line);
    }
  }
}

// While an answer is being revealed, close what is still open, so its marks do not flash up.
function closeOpen(text) {
  if (text.split("\n").filter(line => FENCE.test(line)).length % 2) return text;
  let rest = text.slice(text.lastIndexOf("\n") + 1), found;
  while ((found = EMPHASIS.exec(rest))) rest = rest.slice(0, found.index) + rest.slice(found.index + found[0].length);
  const open = rest.match(/(?<![\p{L}\p{N}_*/\\])\*{1,3}(?=[^\s*./\\])|`/gu);
  return open ? text.trimEnd() + open.reverse().join("") : text;
}

function answerNode(text) {
  const node = element("div", "message answer");
  markdown(node, text);
  return node;
}

function button(label, className, action) {
  const node = element("button", className, label);
  node.type = "button";
  node.addEventListener("click", action);
  return node;
}

function add(node) {
  const atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
  log.append(node);
  if (atEnd || node.classList.contains("approval")) log.scrollTop = log.scrollHeight;
}

function fail(error) { problem = error.message; refresh(); }

function approval(event) {
  const card = element("div", "approval");
  card.dataset.id = event.id;
  card.dataset.search = event.search ? "yes" : "";
  const question = event.search ? "Send this search? It was written after reading command output, and what it finds may be used by a later command."
    : (event.web ? "This command uses text found on the web. Check it carefully. " : "") +
      `Run this ${event.shell} command in ${event.folder}?`;
  card.append(element("p", "", question), element("pre", "", event.command));
  const buttons = element("div", "buttons");
  const choose = reply => {
    buttons.querySelectorAll("button").forEach(b => b.disabled = true);
    api("/api/approve", { id: event.id, reply }).catch(fail);
  };
  buttons.append(button(event.search ? "Search" : "Run", "primary", () => choose("yes")), button(event.several ? "Skip" : "Refuse", "", () => choose("no")));
  if (event.several) buttons.append(button("Stop all", "", () => choose("stop")));
  card.append(buttons);
  add(card);                                        // no button is focused, so a stray Enter cannot run it
  box.blur();
}

function show(event) {
  if (event.type !== "output") output = null;
  if (event.type === "user") { muted = false; add(element("div", "message user", event.text)); }
  else if (event.type === "picture") {
    const figure = element("figure", "message answer");
    const image = element("img");
    image.alt = event.title;
    const atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 80;      // or you are reading further up
    image.onload = () => { if (atEnd) log.scrollTop = log.scrollHeight; };
    image.src = event.data;
    image.title = "Click to enlarge";
    image.addEventListener("click", () => view([...log.querySelectorAll("figure img")].indexOf(image)));
    const link = element("a", "", event.title);
    if (/^https?:\/\//i.test(event.source)) link.href = event.source;
    link.target = "_blank";
    link.rel = "noreferrer";
    const caption = element("figcaption");
    caption.append(link);
    figure.append(image, caption);
    add(figure);
  } else if (event.type === "note") add(element("div", "message note", event.text));
  else if (event.type === "gesture") {
    if (live && $("gestures").checked) act(event.name, true);     // old ones are not repeated after a reload
  } else if (event.type === "error") {
    if (event.camera) $("gestures").checked = false;
    follow = false;
    if (reply) { finishReply(reply); reply = null; }
    add(element("div", "message error", event.text));
  } else if (event.type === "answer") {
    if (reply) {                                     // already on the page: show the rest once it has been said
      const spoken = reply;
      reply = null;
      spoken.full = event.text;
      playing.then(() => finishReply(spoken));
    } else add(answerNode(event.text));
  } else if (event.type === "speech") {
    if (muted && reply) { reply.all += event.text; setText(reply, reply.all); }
    if (!live || muted || !$("aloud").checked) return;
    if (!reply) {
      reply = { node: element("div", "message answer"), all: "" };
      unfinished.add(reply);
      add(reply.node);
    }
    speak(event.text, reply);
  } else if (event.type === "approval") approval(event);
  else if (event.type === "decision") {
    const card = log.querySelector(`[data-id="${CSS.escape(event.id)}"]`);
    if (!card) return;
    card.classList.add("done");
    card.querySelector(".buttons").replaceWith(element("p", "", { yes: card.dataset.search ? "You sent this search." : "You ran this.", no: "You said no.", stop: "You stopped here." }[event.reply]));
  } else if (event.type === "output") {
    if (!output) { output = element("pre", "output"); add(output); }
    const atEnd = output.scrollHeight - output.scrollTop - output.clientHeight < 40;
    output.append(event.text);
    if (atEnd) output.scrollTop = output.scrollHeight;
    log.scrollTop = log.scrollHeight;
  }
}

function refresh() {
  const waiting = log.querySelector(".approval:not(.done)");
  status.textContent = problem || (recording ? "Listening. Press Mic again when you are done."
    : transcribing ? "Writing down what you said..."
    : waiting ? "Waiting for your answer above." : busy ? "Thinking..."
    : !listener || speaking ? "" : awake ? "Listening..." : `Say "Hey ${$("name").textContent}".`);
  if (busy && !waiting && !problem) {
    status.append(button("Stop command", "", () => api("/api/stop", {}).catch(fail)));
  }
  $("send").disabled = busy || transcribing || !!recording;
  $("mic").disabled = (busy || transcribing) && !recording;
  $("new").disabled = busy;
}

async function poll() {
  for (;;) {
    try {
      const data = await (await api(`/api/events?after=${next}&epoch=${epoch}&busy=${busy ? 1 : 0}${$("gestures").checked ? "&camera=1" : ""}`)).json();
      if (data.epoch !== epoch) { viewer.close(); log.textContent = ""; output = null; reply = null; unfinished.clear(); epoch = data.epoch; }
      if (problem.startsWith("Lost")) problem = "";
      document.title = $("name").textContent = data.name;
      data.events.forEach(show);
      next = data.next;
      busy = data.busy;
      live = true;                                   // earlier messages are not read aloud again after a reload
      refresh();
    } catch (error) {
      if (error.status === 401) {
        problem = "This page has no valid key. Open the address that web.py printed.";
        refresh();
        return;
      }
      problem = "Lost the connection to web.py. Is it still running?";
      refresh();
      await new Promise(done => setTimeout(done, 2000));
    }
  }
}

async function send(text) {
  problem = "";
  stopSpeaking();
  try {
    await api("/api/send", { text });
    return true;
  } catch (error) {
    fail(error);
    return false;
  }
}

// ---- pictures: chosen or pasted, then sent with the question
let picture = null;
function choose(file) {
  picture = file;
  $("chosen").hidden = !file;
  $("chosen").querySelector("span").textContent = file ? `Picture: ${file.name}` : "";
  $("file").value = "";                              // so the same file can be chosen again
  box.focus();
}
$("picture").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", () => choose($("file").files[0] || null));
$("drop").addEventListener("click", () => choose(null));
box.addEventListener("paste", event => {
  const file = [...event.clipboardData.files].find(f => f.type.startsWith("image/"));
  // Text copied from a word processor or spreadsheet also carries a picture of itself: paste the text.
  if (file && !event.clipboardData.getData("text/plain")) { event.preventDefault(); choose(file); }
});

// A file dropped anywhere on the page. Without this the browser would leave the page to open it.
const holdsFile = event => [...event.dataTransfer.types].includes("Files");
document.addEventListener("dragover", event => { if (holdsFile(event)) event.preventDefault(); });
document.addEventListener("drop", event => {
  if (!holdsFile(event)) return;
  event.preventDefault();
  const file = [...event.dataTransfer.files].find(f => f.type.startsWith("image/") || /\.(heic|heif|avif)$/i.test(f.name));
  problem = file ? "" : "Unsupported file type. Drop a picture.";
  if (file) choose(file);
  refresh();
});

async function sendPicture(file, text) {
  problem = "";
  stopSpeaking();
  try {
    await api("/api/look", new Blob([JSON.stringify({ name: file.name, text }) + "\n", file]), "application/octet-stream");
    return true;
  } catch (error) {
    fail(error);
    return false;
  }
}

$("form").addEventListener("submit", async event => {
  event.preventDefault();
  const text = box.value.trim(), file = picture;
  if (!(text || file) || $("send").disabled) return;
  if (await (file ? sendPicture(file, text) : send(text))) {
    box.value = "";
    grow();
    if (file) choose(null);
  }
});

function grow() {
  box.style.height = "auto";
  box.style.height = box.scrollHeight + 2 + "px";
}
box.addEventListener("input", grow);
box.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("form").requestSubmit();
  }
});

$("new").addEventListener("click", () => { problem = ""; stopSpeaking(); choose(null); api("/api/new", {}).catch(fail); });

// ---- the picture viewer: by button, key or hand gesture
const viewer = $("viewer"), stage = $("stage"), shownImage = stage.querySelector("img");
let viewing = 0, zoom = 1;

function resize() {
  const fit = Math.min(stage.clientWidth / shownImage.naturalWidth, stage.clientHeight / shownImage.naturalHeight);
  if (!Number.isFinite(fit)) return;
  shownImage.style.width = `${shownImage.naturalWidth * fit * zoom}px`;
  stage.scrollLeft = (stage.scrollWidth - stage.clientWidth) / 2;
  stage.scrollTop = (stage.scrollHeight - stage.clientHeight) / 2;
}
shownImage.addEventListener("load", resize);
window.addEventListener("resize", () => { if (viewer.open) resize(); });

function view(index) {
  const pictures = log.querySelectorAll("figure img");
  if (!pictures.length) return;
  viewing = Math.max(0, Math.min(index, pictures.length - 1));
  zoom = 1;
  $("caption").textContent = `${viewing + 1} of ${pictures.length}: ${pictures[viewing].alt}`;
  shownImage.alt = pictures[viewing].alt;
  if (!viewer.open) viewer.showModal();
  if (shownImage.src === pictures[viewing].src) resize();
  else shownImage.src = pictures[viewing].src;
}

let hintTimer = 0;
function act(name, byHand) {
  const count = log.querySelectorAll("figure img").length;
  if (name === "close") return viewer.close();
  if (!count) return;
  if (!viewer.open) {
    view(count - 1);                                      // the latest picture
    if (name === "next" || name === "previous") { if (name === "previous") view(count - 2); }
    else if (name === "zoom_in") { zoom = 1.5; resize(); }
  } else if (name === "next" || name === "previous") view(viewing + (name === "next" ? 1 : -1));
  else if (name === "zoom_in") { zoom = Math.min(zoom * 1.5, 6); resize(); }
  else if (zoom > 1) { zoom = Math.max(zoom / 1.5, 1); resize(); }
  else viewer.close();                                    // zooming out of the whole picture leaves it
  if (byHand) {
    $("hint").textContent = `(${name.replace("_", " ")})`;
    clearTimeout(hintTimer);
    hintTimer = setTimeout(() => { $("hint").textContent = ""; }, 1500);
  }
}
viewer.addEventListener("click", event => { if (event.target.dataset.do) act(event.target.dataset.do); });
viewer.addEventListener("keydown", event => {
  const name = { ArrowRight: "next", ArrowLeft: "previous", "+": "zoom_in", "=": "zoom_in", "-": "zoom_out" }[event.key];
  if (name && !event.ctrlKey && !event.metaKey && !event.altKey) { event.preventDefault(); act(name); }     // Ctrl + and - zoom the browser
});

$("gestures").addEventListener("change", async () => {
  problem = "";
  const box = $("gestures"), on = box.checked;
  box.disabled = true;                                   // the camera takes a moment to start
  try {
    await api("/api/gestures", { on });
  } catch (error) {
    box.checked = false;
    problem = error.message;
  }
  box.disabled = false;
  refresh();
});
// Closing or reloading the page that has the camera turns it off. Another page opening leaves it alone.
window.addEventListener("pagehide", () => {
  if (!$("gestures").checked) return;
  $("gestures").checked = false;
  fetch("/api/gestures", { method: "POST", keepalive: true, body: JSON.stringify({ on: false }),
                           headers: { "X-Jarvis-Key": key, "Content-Type": "application/json" } }).catch(() => {});
});

// ---- voice out: web.py makes the sound with the same Kokoro voice
function stopSpeaking() {
  voiceRun++;                                        // drops whatever is still queued
  speaking = 0;
  follow = false;
  making = playing = Promise.resolve();
  if (player) { player.pause(); URL.revokeObjectURL(player.src); player = null; }
  unfinished.forEach(finishReply);
}
// The text of an answer that is not being said (any more) appears at once.
function finishReply(answer) {
  setText(answer, answer.full ?? answer.all);
  if (answer.full !== undefined) unfinished.delete(answer);
}
function setText(answer, text) {
  const atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
  markdown(answer.node, text);
  if (atEnd) log.scrollTop = log.scrollHeight;
}
// Show as much of a piece as has been said. There are no word times, so longer words get more of the sound.
function reveal(answer, before, text, sound) {
  const done = sound.currentTime / sound.duration || 0;
  let shown = "", used = 0;
  for (const word of text.includes("```") ? [text] : text.match(/\s*\S+\s*/g) || [text]) {
    if (used / text.length > done) break;
    shown += word;
    used += word.length;
  }
  setText(answer, closeOpen(before + shown));
}
// Pieces of an answer arrive one by one. Each is made while the one before it plays.
function speak(text, answer) {
  const run = voiceRun, before = answer.all;
  answer.all += text;
  speaking++;
  const sound = making.then(async () => run === voiceRun ? (await api("/api/speak", { text })).blob() : null);
  making = sound.catch(() => {});
  playing = playing.then(async () => {
    const blob = await sound;
    if (run !== voiceRun) return;
    if (blob.size) {
      player = new Audio(URL.createObjectURL(blob));
      const current = player;
      const timer = setInterval(() => { if (run === voiceRun) reveal(answer, before, text, current); }, 40);
      try {
        await new Promise((done, broken) => {
          current.onended = current.onpause = done;
          current.onerror = () => broken(new Error("The sound could not be played."));
          current.play().catch(broken);
        });
      } finally {
        clearInterval(timer);
        URL.revokeObjectURL(current.src);
      }
    }
    if (run === voiceRun) setText(answer, before + text);
  }).catch(error => {
    if (run !== voiceRun || error.name === "AbortError") return;
    setText(answer, before + text);
    fail(error);
  }).finally(() => { if (run === voiceRun) { speaking--; refresh(); } });
}
$("aloud").addEventListener("change", () => { if (!$("aloud").checked) stopSpeaking(); });

document.addEventListener("keydown", event => {
  if (event.key === "Escape") { muted = true; stopSpeaking(); refresh(); }
});

// ---- voice in: raw samples go to web.py, which runs faster-whisper
async function openMic(hear) {
  if (!navigator.mediaDevices) throw new Error("This browser does not allow the microphone here.");
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const context = new AudioContext();
  const source = context.createMediaStreamSource(stream);
  const tap = context.createScriptProcessor(4096, 1, 1);
  tap.onaudioprocess = event => hear(new Float32Array(event.inputBuffer.getChannelData(0)));
  source.connect(tap);
  tap.connect(context.destination);
  return { stream, context, tap };
}

async function closeMic({ stream, context, tap }) {
  tap.onaudioprocess = null;
  stream.getTracks().forEach(track => track.stop());
  await context.close();
}

async function startRecording() {
  const chunks = [];
  recording = { ...await openMic(chunk => chunks.push(chunk)), chunks };
}

async function stopRecording() {
  const mic = recording, { context, chunks } = mic;
  recording = null;
  await closeMic(mic);
  transcribing = true;
  refresh();
  try {
    const { text } = await (await api(`/api/listen?rate=${context.sampleRate}`, new Blob(chunks), "application/octet-stream")).json();
    if (text) await send(text);
    else problem = "I did not hear anything.";
  } finally {
    transcribing = false;
  }
}

$("mic").addEventListener("click", async () => {
  problem = "";
  $("mic").disabled = true;
  stopSpeaking();
  try {
    if (recording) await stopRecording();
    else await startRecording();
  } catch (error) {
    problem = error.message;
  }
  $("mic").classList.toggle("recording", !!recording);
  refresh();
});

// ---- wake word: while it is on, web.py hears the microphone and waits for "hey Jarvis"
function deaf() {                                    // not while Jarvis is working or talking
  return busy || speaking > 0 || !!recording || transcribing;
}

let wakeRun = 0;                                     // changes whenever the box does

async function startListening() {
  const run = ++wakeRun;
  let waiting = [], sending = false, fresh = true;
  // Load the speech model before the microphone opens, so nothing said during a slow first load is acted on later.
  await api("/api/wake?rate=16000&reset=1", new Blob([]), "application/octet-stream");
  if (run !== wakeRun) return;
  const mine = await openMic(async chunk => {
    if (deaf()) { waiting = []; fresh = true; awake = false; return; }
    waiting.push(chunk);
    if (waiting.length > 350) waiting.shift();       // keep about 30 seconds while web.py is busy
    if (sending || waiting.length < 3) return;       // about a quarter of a second
    sending = true;
    const blocks = waiting, reset = fresh, again = fresh && follow;
    waiting = []; fresh = false;
    if (again) follow = false;
    try {
      const path = `/api/wake?rate=${mine.context.sampleRate}${reset ? "&reset=1" : ""}${again ? "&follow=1" : ""}`;
      const heard = await (await api(path, new Blob(blocks), "application/octet-stream")).json();
      if (listener === mine && !deaf()) {
        awake = heard.awake;
        if (heard.text) {
          $("aloud").checked = true;
          busy = true;                               // stops listening until the answer is in
          if (await send(heard.text)) follow = true; // listen again once this has been answered
          else busy = false;
        }
        refresh();
      }
    } catch (error) {
      if (listener === mine) { $("wake").checked = false; await stopListening(); fail(error); }
    }
    sending = false;
  });
  if (run !== wakeRun) return closeMic(mine);        // unticked, or ticked again, while the microphone was starting
  listener = mine;
}

async function stopListening() {
  follow = false;
  wakeRun++;
  const mic = listener;
  listener = null;
  awake = false;
  if (mic) await closeMic(mic);
}

$("wake").addEventListener("change", async () => {
  problem = "";
  try {
    if ($("wake").checked) {
      $("aloud").checked = true;                     // hands-free answers are spoken
      await startListening();
    } else await stopListening();
  } catch (error) {
    $("wake").checked = false;
    problem = error.message;
  }
  refresh();
});

poll();
