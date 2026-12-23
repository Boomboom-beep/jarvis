"use strict";
// Everything from the model or a command is put on the page with textContent, never as HTML.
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
  if (event.type === "user") add(element("div", "message user", event.text));
  else if (event.type === "note") add(element("div", "message note", event.text));
  else if (event.type === "error") add(element("div", "message error", event.text));
  else if (event.type === "answer") {
    add(element("div", "message answer", event.text));
    if (live && $("aloud").checked) speak(event.text);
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
    : waiting ? "Waiting for your answer above." : busy ? "Thinking..." : "");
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
      const data = await (await api(`/api/events?after=${next}&epoch=${epoch}&busy=${busy ? 1 : 0}`)).json();
      if (data.epoch !== epoch) { log.textContent = ""; output = null; epoch = data.epoch; }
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

$("form").addEventListener("submit", async event => {
  event.preventDefault();
  const text = box.value.trim();
  if (!text || $("send").disabled) return;
  if (await send(text)) { box.value = ""; grow(); }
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

$("new").addEventListener("click", () => { problem = ""; stopSpeaking(); api("/api/new", {}).catch(fail); });

// ---- voice out: web.py makes the sound with the same Kokoro voice
function stopSpeaking() {
  if (player) { player.pause(); URL.revokeObjectURL(player.src); player = null; }
}
async function speak(text) {
  stopSpeaking();
  try {
    const sound = await (await api("/api/speak", { text })).blob();
    if (!sound.size || !$("aloud").checked) return;
    stopSpeaking();
    player = new Audio(URL.createObjectURL(sound));
    await player.play();
  } catch (error) {
    if (error.name !== "AbortError") fail(error);
  }
}
$("aloud").addEventListener("change", () => { if (!$("aloud").checked) stopSpeaking(); });

// ---- voice in: raw samples go to web.py, which runs faster-whisper
async function startRecording() {
  if (!navigator.mediaDevices) throw new Error("This browser does not allow the microphone here.");
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const context = new AudioContext();
  const source = context.createMediaStreamSource(stream);
  const tap = context.createScriptProcessor(4096, 1, 1);
  const chunks = [];
  tap.onaudioprocess = event => chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
  source.connect(tap);
  tap.connect(context.destination);
  recording = { stream, context, chunks };
}

async function stopRecording() {
  const { stream, context, chunks } = recording;
  recording = null;
  stream.getTracks().forEach(track => track.stop());
  await context.close();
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

poll();
