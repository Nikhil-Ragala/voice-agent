const AUDIO = 1, FRAME = 2, TTS_RATE = 24000;
const $ = (id) => document.getElementById(id);
// Add a chat bubble. textContent keeps transcripts from being read as HTML.
function bubble(kind, text) {
  const div = document.createElement("div");
  div.className = "msg " + kind;
  div.textContent = text;
  $("chat").append(div);
  $("chat").scrollTop = 1e9;
}

function showTimings(k) {
  const stages = {
    pause: k.endpoint_ms, transcript: k.stt_ms - k.endpoint_ms,
    model: k.llm_ms - k.stt_ms, voice: k.ttfab_ms - k.llm_ms,
  };
  for (const [name, ms] of Object.entries(stages)) {
    $("bar-" + name).style.width = Math.min(100, ms / 15) + "%";   // full bar = 1.5 s
    $("ms-" + name).textContent = ms + " ms";
  }
  $("total").textContent = k.ttfab_ms + " ms to first audio";
}

let ws, player, playAt = 0, playing = new Set();
let muted = false;   // drop late audio from a reply that was stopped

function send(kind, buffer) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  const out = new Uint8Array(buffer.byteLength + 1);
  out[0] = kind;
  out.set(new Uint8Array(buffer), 1);
  ws.send(out);
}

// Queue 16-bit PCM chunks back to back for gapless playback.
function playChunk(buffer) {
  const pcm = new Int16Array(buffer, 0, buffer.byteLength >> 1);
  if (!pcm.length) return;
  const audio = player.createBuffer(1, pcm.length, TTS_RATE);
  const out = audio.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) out[i] = pcm[i] / 32768;
  const src = player.createBufferSource();
  src.buffer = audio;
  src.connect(player.destination);
  playAt = Math.max(playAt, player.currentTime + 0.01);
  src.start(playAt);
  playAt += audio.duration;
  playing.add(src);
  src.onended = () => playing.delete(src);
}

function silence() {
  const wasPlaying = playing.size > 0;
  muted = true;
  for (const src of playing) src.stop();
  playing.clear();
  playAt = 0;
  return wasPlaying;
}

function stopPlayback() {
  const wasPlaying = silence();
  ws.send(JSON.stringify({ type: "stopped", was_playing: wasPlaying }));
}

function onMessage(e) {
  if (typeof e.data !== "string") return muted ? undefined : playChunk(e.data);
  const m = JSON.parse(e.data);
  if (m.type === "frame") $("frames").textContent = `${m.kept} keyframes kept from ${m.received} frames`;
  else if (m.type === "speech_start") setState("hearing", "Hearing you");
  else if (m.type === "speech_end") setState("thinking", "Thinking");
  else if (m.type === "idle") setState("listening", "Listening");
  else if (m.type === "stop") stopPlayback();
  else if (m.type === "user") {
    muted = false;
    const last = $("chat").lastElementChild;
    if (m.merged && last && last.classList.contains("you")) last.textContent = m.text;   // same answer, continued
    else bubble("you", m.text);
  }
  else if (m.type === "view") $("view").src = m.image;
  else if (m.type === "assistant") {
    setState("listening", "Listening");
    bubble("nova", m.text);
    $("sent").textContent = m.saw ? "Nova used this picture" : "Picture not used (free-tier limit)";
    showTimings(m.marks);
  } else if (m.type === "error") bubble("error", m.message);
}

function setState(kind, text) {
  $("state").className = kind;
  $("state").textContent = text;
}

function setMode(mode) {
  document.querySelectorAll("[data-mode]").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "mode", mode }));
}

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    setState("listening", "Listening");
    setMode(document.querySelector("[data-mode].on").dataset.mode);
    $("stop").disabled = false;
  };
  ws.onmessage = onMessage;
  ws.onclose = () => { setState("", "Reconnecting..."); setTimeout(connect, 1500); };
}

async function start() {
  $("start").disabled = true;
  try {
    const media = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
      video: { width: 640, height: 480 },
    });
    $("video").srcObject = media;
    player = new AudioContext();
    connect();

    const mic = new AudioContext({ sampleRate: 16000 });
    await mic.audioWorklet.addModule("/static/worklet.js");
    const node = new AudioWorkletNode(mic, "pcm");
    node.port.onmessage = (e) => send(AUDIO, e.data);
    mic.createMediaStreamSource(media).connect(node);

    const canvas = document.createElement("canvas");
    canvas.width = 640; canvas.height = 480;
    setInterval(() => {
      canvas.getContext("2d").drawImage($("video"), 0, 0, 640, 480);
      canvas.toBlob(async (b) => b && send(FRAME, await b.arrayBuffer()), "image/jpeg", 0.85);
    }, 500);
  } catch (err) {
    bubble("error", err.message);
    $("start").disabled = false;
  }
}
$("start").onclick = start;
$("stop").onclick = () => {
  const n = playing.size;
  silence();   // instant: do not wait for the server
  $("stopmsg").textContent = n ? `Stopped ${n} sounds` : "Nothing was playing";
  setTimeout(() => ($("stopmsg").textContent = ""), 2500);
  ws.send(JSON.stringify({ type: "interrupt" }));
  setState("listening", "Listening");
};
document.querySelectorAll("[data-mode]").forEach((b) => (b.onclick = () => setMode(b.dataset.mode)));
