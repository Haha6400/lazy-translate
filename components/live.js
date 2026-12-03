// Streams the microphone to Gemini Live Translate and shows both languages as they arrive.
// Python supplies a short-lived token when Start is pressed, and gets the transcript on Stop.

const CHUNK_SAMPLES = 1600; // 100 ms at 16 kHz, as Gemini recommends
const MAX_WAITING_CHUNKS = 300; // keep up to 30 s of speech while (re)connecting
const MAX_FAILURES = 4;
const SILENCE = new Int16Array(CHUNK_SAMPLES);

// Runs on the audio thread: averages the microphone down to 16 kHz 16-bit samples.
const WORKLET = `
registerProcessor("pcm", class extends AudioWorkletProcessor {
  constructor() { super(); this.out = new Int16Array(${CHUNK_SAMPLES}); this.n = 0; this.sum = 0; this.count = 0; this.phase = 0; }
  process([input]) {
    for (const sample of input[0] ?? []) {
      this.sum += sample; this.count++; this.phase += 16000;
      if (this.phase < sampleRate) continue;
      this.phase -= sampleRate;
      const value = Math.max(-1, Math.min(1, this.sum / this.count));
      this.out[this.n++] = value * 32767; this.sum = this.count = 0;
      if (this.n === this.out.length) { this.port.postMessage(this.out.slice()); this.n = 0; }
    }
    return true;
  }
});`;

const JAPANESE = /[々぀-ヿ㐀-鿿ｦ-ﾟ]/gu;
const ENDING = /[.!?…]["'”’)]*(?=\s|$)|[。！？]["'”’」』）)]*/gu;
const isFinished = (text) => /[.!?…。！？]["'”’」』）)]*\s*$/u.test(text);
// Japanese has no spaces between words; two characters count as about one English word.
const countWords = (text) => (text.match(JAPANESE)?.length ?? 0) / 2
  + (text.replace(JAPANESE, " ").match(/[\p{L}\p{N}]+/gu)?.length ?? 0);
const needsSpace = (before, after) => !/[　-鿿！-ﾟ]$/u.test(before)
  && !/^[　-鿿！-ﾟ]/u.test(after);
const joinText = (list) => list.reduce(
  (all, { text }) => all + (all && needsSpace(all, text) ? " " : "") + text, "");

// Gemini puts spaces between Japanese words. Keep only those between Latin words or numbers.
const tidyJapanese = (before, text) => (before.slice(-1) + text)
  .replace(/\s+/gu, (space, at, all) => {
    const isLatin = (c) => /[\p{Script=Latin}\p{N}.,!?%]/u.test(c ?? "");
    const next = all[at + space.length];
    return isLatin(all[at - 1]) && (next === undefined || isLatin(next)) ? " " : "";
  })
  .replace(/([\u3005\u3040-\u30ff\u3400-\u9fff])([?!])/gu, (_, c, mark) => c + (mark === "?" ? "？" : "！"))
  .slice(before.slice(-1).length);

// Split a stream into sentences. `marks` says when each part of the text arrived.
function sentences({ text, marks }, includeUnfinished = true) {
  const ends = [...text.matchAll(ENDING)].map((m) => m.index + m[0].length)
    .filter((to) => !/\b(Mr|Mrs|Ms|Dr|Prof|vs|No)\.$/u.test(text.slice(0, to)));
  if (includeUnfinished && text.slice(ends.at(-1) ?? 0).trim()) ends.push(text.length);
  const arrived = (at) => marks.findLast(([offset]) => offset <= at)?.[1] ?? 0;
  let from = 0;
  return ends.map((to) => {
    const start = from + text.slice(from, to).search(/\S/u);
    from = to;
    return { text: text.slice(start, to), to, start: arrived(start), end: arrived(to - 1) };
  });
}

// Pair the sentences of both languages by length, timing, questions and numbers. One sentence may be translated
// as two or three, or the other way round. The delay may grow during long speech, so each pair
// is compared with the delay of the pair before it. Returns groups as [source from, source to, translation from, translation to].
const SHAPES = [[1, 1, 0], [1, 2, 1], [2, 1, 1], [2, 2, 1.5], [1, 3, 2], [3, 1, 2]];
const WORD_RATIO = { "en-vi": 1.3, "ja-vi": 1, "ja-en": 0.7, "vi-ja": 1 }; // measured on real sessions
const OPEN_ROWS = 3; // newest rows that may still change
const TYPICAL_DELAY = 1.5; // seconds, when the translation has caught up

// How badly two texts disagree on question marks and numbers, which survive translation.
function clues(source, translated) {
  const numbers = (text) => new Set(text.match(/\d+/gu));
  const asks = (text) => text.match(/[?？]/gu)?.length ?? 0;
  const from = numbers(source), to = numbers(translated);
  const different = [...from].filter((n) => !to.has(n)).length + [...to].filter((n) => !from.has(n)).length;
  return Math.min(different, 3) + 2 * Math.min(Math.abs(asks(source) - asks(translated)), 1);
}

export function align(source, translated, pair, allSource = true, startDelay = TYPICAL_DELAY) {
  const best = Array.from({ length: source.length + 1 }, () => Array(translated.length + 1).fill(null));
  best[0][0] = { cost: 0, delay: startDelay };
  for (let i = 0; i <= source.length; i++) {
    for (let j = 0; j <= translated.length; j++) {
      if (!best[i][j]) continue;
      for (const [di, dj, penalty] of SHAPES) {
        const x = i + di, y = j + dj;
        if (x > source.length || y > translated.length) continue;
        const said = joinText(source.slice(i, x)), result = joinText(translated.slice(j, y));
        const ratio = Math.log((countWords(result) + 1) / (countWords(said) * WORD_RATIO[pair] + 1));
        const delay = translated[y - 1].end - source[x - 1].end;
        const change = (delay - best[i][j].delay) / 2;
        const tooEarly = Math.min(0, delay + 0.5); // a translation can't end before the speech
        const cost = best[i][j].cost + penalty + 2 * ratio ** 2 + change ** 2
          + 4 * tooEarly ** 2 + clues(said, result);
        if (!best[x][y] || cost < best[x][y].cost) best[x][y] = { cost, delay, i, j };
      }
    }
  }
  let x = source.length, y = translated.length;
  if (!allSource) { // the newest speech may not be translated yet
    for (let i = 0; i <= source.length; i++) {
      if (best[i][y] && (!best[x][y] || best[i][y].cost < best[x][y].cost)) x = i;
    }
  }
  if (!best[x][y]) return null;
  const groups = [];
  while (x || y) {
    const { i, j } = best[x][y];
    groups.unshift([i, x, j, y]);
    [x, y] = [i, j];
  }
  return groups;
}

// Gemini sends the two languages as separate streams, with the translation running late.
// Text is collected in a block, and leaves it as rows once both languages have caught up.
export class Transcript {
  rows = [];
  block = null;
  delay = TYPICAL_DELAY;

  constructor(pair = "en-vi") { this.pair = pair; }

  add(part, text, time) {
    if (!this.block) {
      if (!text.trim()) return;
      this.block = { start: time, end: time, text: { text: "", marks: [] }, translation: { text: "", marks: [] } };
    }
    const stream = this.block[part];
    if (this.pair.split("-")[part === "text" ? 0 : 1] === "ja") text = tidyJapanese(stream.text, text);
    stream.marks.push([stream.text.length, time]);
    stream.text += text;
    this.block.end = time;
  }

  // Move whatever is complete into rows. Returns true if anything changed.
  settle(time) {
    const block = this.block;
    if (!block) return false;
    const quiet = time - block.end;
    const { text: source, translation: translated } = block;
    const matched = isFinished(source.text) && isFinished(translated.text)
      && sentences(source).length === sentences(translated).length;
    const both = source.text.trim() && translated.text.trim();
    // Messages arrive about once a second, so a shorter silence doesn't mean it has finished.
    if ((matched && quiet > 2) || (both && quiet > 4) || quiet > 10) {
      this.close();
      return true;
    }
    return this.advance();
  }

  // During non-stop speech, finish the older rows and keep the newest, less certain ones open.
  advance() {
    const { text: source, translation: translated } = this.block;
    const from = sentences(source, false), to = sentences(translated, false);
    if (to.length < OPEN_ROWS + 3) return false;
    const groups = align(from, to, this.pair, false, this.delay)?.slice(0, -OPEN_ROWS);
    // Its translation may still be arriving, so the last spoken sentence always stays open.
    while (groups?.length && groups.at(-1)[1] === from.length) groups.pop();
    if (!groups?.length) return false;
    this.push(from, to, groups);
    const [, lastSource, , lastTranslated] = groups.at(-1);
    this.delay = to[lastTranslated - 1].end - from[lastSource - 1].end;
    for (const [stream, cut] of [[source, from[lastSource - 1].to], [translated, to[lastTranslated - 1].to]]) {
      const before = stream.marks.findLast(([offset]) => offset <= cut);
      stream.marks = [[0, before[1]], ...stream.marks.filter(([offset]) => offset > cut)
        .map(([offset, time]) => [offset - cut, time])];
      stream.text = stream.text.slice(cut);
    }
    this.block.start = from[lastSource]?.start ?? this.block.end;
    return true;
  }

  close() {
    const block = this.block;
    if (!block) return;
    this.block = null;
    const source = sentences(block.text), translated = sentences(block.translation);
    const groups = source.length && translated.length 
      ? align(source, translated, this.pair, true, this.delay) : null;
    this.delay = TYPICAL_DELAY; // after a pause the translation has caught up
    if (groups) this.push(source, translated, groups);
    else this.rows.push({ start: block.start, end: block.end,
      text: block.text.text.trim(), translation: block.translation.text.trim() });
  }

  push(source, translated, groups) {
    for (const [i, x, j, y] of groups) {
      this.rows.push({ start: source[i].start, end: Math.max(source[x]?.start ?? source[x - 1].end, source[i].start),
        text: joinText(source.slice(i, x)), translation: joinText(translated.slice(j, y)) });
    }
  }
}

const clock = (seconds) => {
  const s = Math.floor(seconds), pad = (n) => String(n).padStart(2, "0");
  return (s >= 3600 ? `${Math.floor(s / 3600)}:` : "") + `${pad(Math.floor(s / 60) % 60)}:${pad(s % 60)}`;
};

const toBase64 = (samples) => {
  let binary = "";
  for (const byte of new Uint8Array(samples.buffer)) binary += String.fromCharCode(byte);
  return btoa(binary);
};

class Live {
  state = "idle"; // idle -> starting -> live -> stopping -> idle

  constructor(root) {
    this.root = root;
    this.$ = (name) => root.querySelector(`.${name}`);
    this.$("start").onclick = () => this.start();
    this.$("stop").onclick = () => this.stop();
    this.warn = (event) => event.preventDefault();
  }

  // Called by Streamlit on every rerun.
  update({ data, setTriggerValue }) {
    this.send = setTriggerValue;
    const session = data?.session;
    if (this.state === "idle" && data?.active) this.send("done", { id: session?.id, rows: [] }); // the page lost it
    if (this.state !== "starting" || this.session || session?.id !== this.id) return;
    if (session.error) return this.finish(session.error);
    this.session = session;
    this.transcript.pair = `${session.spoken}-${session.target}`;
    this.connect();
  }

  async start() {
    if (this.state !== "idle") return;
    this.state = "starting";
    this.id = crypto.randomUUID();
    this.session = this.socket = null;
    this.sockets = new Set();
    this.waiting = [];
    this.failures = 0;
    this.transcript = new Transcript();
    this.$("rows").replaceChildren();
    this.$("rows").hidden = this.$("error").hidden = true;
    this.$("audio").hidden = true;
    this.show("Allow the microphone…");
    try {
      this.context = new AudioContext(); // must be created inside the click
      this.stream = await navigator.mediaDevices.getUserMedia(
        { audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
      const url = URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" }));
      await this.context.audioWorklet.addModule(url);
      URL.revokeObjectURL(url);
      await this.context.resume();
    } catch (error) {
      return this.finish(error?.name === "NotAllowedError"
        ? "Microphone access is blocked. Allow it in your browser's site settings, then try again."
        : "The microphone couldn't be started. Check that one is connected and not in use.", false);
    }
    const node = new AudioWorkletNode(this.context, "pcm");
    node.port.onmessage = ({ data }) => this.onAudio(data);
    this.context.createMediaStreamSource(this.stream).connect(node);
    node.connect(this.context.destination); // outputs silence; keeps the node running
    this.context.onstatechange = () => {
      if (this.state === "live" && this.context.state !== "running") this.context.resume().catch(() => {});
    };
    this.stream.getAudioTracks()[0].onended = () => this.stop("The microphone was disconnected.");
    this.startedAt = performance.now();
    this.record();
    navigator.wakeLock?.request("screen").then((lock) => { this.lock = lock; }).catch(() => {});
    addEventListener("beforeunload", this.warn);
    this.timer = setInterval(() => this.tick(), 250);
    this.show("Connecting…");
    this.send("start", this.id); // Python answers through update()
  }

  now() { return (performance.now() - this.startedAt) / 1000; }

  record() {
    this.parts = [];
    const type = ["audio/mp4;codecs=mp4a.40.2", "audio/mp4"].find((t) => globalThis.MediaRecorder?.isTypeSupported(t));
    if (!type) return; // no .m4a support in this browser
    try {
      this.recorder = new MediaRecorder(this.stream, { mimeType: type, audioBitsPerSecond: 64000 });
      this.recorder.ondataavailable = ({ data }) => data.size && this.parts.push(data);
      this.recorder.start(5000);
    } catch { this.recorder = null; }
  }

  onAudio(samples) {
    if (this.state !== "starting" && this.state !== "live") return;
    this.waiting.push(samples);
    if (this.waiting.length > MAX_WAITING_CHUNKS) this.waiting.shift();
    this.flush();
  }

  flush() {
    if (this.socket?.readyState !== WebSocket.OPEN) return;
    for (const samples of this.waiting.splice(0)) this.sendAudio(this.socket, samples);
  }

  sendAudio(socket, samples) {
    if (socket?.readyState !== WebSocket.OPEN) return;
    socket.send(JSON.stringify(
      { realtimeInput: { audio: { data: toBase64(samples), mimeType: "audio/pcm;rate=16000" } } }));
  }

  connect() {
    this.connecting = true;
    const socket = new WebSocket(`${this.session.url}?access_token=${encodeURIComponent(this.session.token)}`);
    socket.binaryType = "arraybuffer"; // Gemini sends JSON in binary frames
    this.sockets.add(socket);
    const heard = new Set(); // what this connection has sent: text, translation
    const giveUp = setTimeout(() => socket.close(), 15000);
    socket.onopen = () => socket.send(JSON.stringify({ setup: this.session.setup }));
    socket.onmessage = ({ data }) => {
      const message = JSON.parse(typeof data === "string" ? data : new TextDecoder().decode(data));
      if (message.setupComplete) {
        clearTimeout(giveUp);
        this.connecting = false;
        const old = this.socket;
        this.socket = socket; // speech goes to the new connection from here on
        if (old?.readyState === WebSocket.OPEN) {
          const silence = setInterval(() => this.sendAudio(old, SILENCE), 100);
          setTimeout(() => { clearInterval(silence); old.close(); }, 6000); // let it finish its last sentence
        }
        if (this.state === "starting") this.state = "live";
        this.flush();
      }
      const content = message.serverContent;
      if (content?.inputTranscription?.text) this.onText("text", content.inputTranscription.text, heard);
      if (content?.outputTranscription?.text) this.onText("translation", content.outputTranscription.text, heard);
      if (message.goAway && socket === this.socket && !this.connecting && this.state === "live") this.connect();
    };
    socket.onclose = () => {
      clearTimeout(giveUp);
      this.sockets.delete(socket);
      const current = socket === this.socket;
      if (current) this.socket = null;
      else if (this.socket || !this.connecting) return; // an old connection that was replaced
      this.connecting = false;
      if (this.state !== "live" && this.state !== "starting") return;
      if (++this.failures >= MAX_FAILURES) {
        this.stop("The connection to Gemini was lost. Its usage limit may be reached; try again later.");
        return;
      }
      setTimeout(() => {
        if ((this.state === "live" || this.state === "starting") && !this.socket && !this.connecting) this.connect();
      }, 500 * 2 ** this.failures);
    };
  }

  onText(part, text, heard) {
    if (this.state === "idle") return;
    this.failures = 0;
    this.lastText = performance.now();
    // A new connection starts without a space, so don't glue it to the last word.
    const before = this.transcript.block?.[part].text ?? "";
    const glued = !heard.has(part) && before && needsSpace(before, text) && !/^\s/u.test(text);
    this.transcript.add(part, (glued ? " " : "") + text, this.now());
    heard.add(part);
    this.draw();
  }

  tick() {
    if (this.transcript.settle(this.now())) this.draw();
    if (this.state === "live") this.show(this.socket ? `Listening · ${clock(this.now())}` : "Reconnecting…");
    if (this.state === "live" && this.now() > this.session.maxMinutes * 60) {
      this.stop(`Stopped after ${this.session.maxMinutes} minutes, the longest session allowed.`);
    }
    if (this.state === "stopping") {
      const now = performance.now(), waited = now - this.stoppedAt;
      const quiet = now - Math.max(this.lastText ?? 0, this.stoppedAt);
      if (quiet > 3000 || waited > 12000 || (!this.sockets.size && !this.connecting)) this.finish(this.reason);
    }
  }

  draw() {
    const box = this.$("rows"), { rows, block } = this.transcript;
    const follow = box.hidden || box.scrollHeight - box.scrollTop - box.clientHeight < 60;
    box.hidden = false;
    // Finished rows never change, so only the growing block is redrawn.
    this.pending?.remove();
    while (box.children.length < rows.length) box.append(this.row(rows[box.children.length]));
    this.pending = block ? this.row({ start: block.start, text: block.text.text, translation: block.translation.text }) : null;
    if (this.pending) box.append(this.pending);
    if (follow) box.scrollTop = box.scrollHeight;
  }

  row({ start, text, translation }) {
    const row = document.createElement("div");
    row.className = "row";
    const { spoken, target } = this.session;
    for (const [name, content, lang] of [
      ["time", clock(start)], ["text", text, spoken], ["translation", translation || "…", target]]) {
      const cell = document.createElement("div");
      cell.className = name;
      cell.textContent = content;
      if (lang) cell.lang = lang;
      row.append(cell);
    }
    return row;
  }

  // Stop listening, then wait for the last words to be translated.
  stop(reason = "") {
    if (this.state !== "live" && this.state !== "starting") return;
    this.state = "stopping";
    this.reason = reason;
    this.stoppedAt = performance.now();
    this.releaseMicrophone();
    this.show("Finishing the last sentence…");
    this.flush();
    // Gemini only keeps translating while audio arrives, so send silence until it has caught up.
    this.silence = setInterval(() => this.sendAudio(this.socket, SILENCE), 100);
  }

  releaseMicrophone() {
    const { recorder, parts } = this;
    this.recorder = null;
    if (recorder && recorder.state !== "inactive") {
      recorder.onstop = () => this.offerAudio(new Blob(parts, { type: "audio/mp4" }));
      recorder.stop();
    }
    this.stream?.getTracks().forEach((track) => { track.onended = null; track.stop(); });
    this.context?.close().catch(() => {});
    this.lock?.release().catch(() => {});
    this.stream = this.context = this.lock = null;
  }

  offerAudio(blob) {
    if (!blob.size) return;
    const link = this.$("audio");
    if (link.href) URL.revokeObjectURL(link.href);
    link.href = URL.createObjectURL(blob);
    link.download = "live-session.m4a";
    link.hidden = false;
  }

  finish(error = "", tellPython = true) {
    clearInterval(this.timer);
    clearInterval(this.silence);
    removeEventListener("beforeunload", this.warn);
    this.releaseMicrophone();
    this.state = "idle";
    for (const socket of this.sockets) socket.close();
    this.socket = null;
    this.transcript.close();
    const { rows } = this.transcript;
    this.pending = null;
    this.$("rows").replaceChildren();
    this.$("rows").hidden = true; // Python shows the finished transcript below
    this.$("error").textContent = error || (tellPython && !rows.length ? "No speech was heard." : "");
    this.$("error").hidden = !this.$("error").textContent;
    this.show("");
    if (tellPython) this.send("done", { id: this.id, rows });
  }

  show(status) {
    this.$("status").textContent = status;
    this.$("start").hidden = this.state !== "idle";
    this.$("stop").hidden = this.state === "idle";
    this.$("stop").disabled = this.state !== "live";
  }

  // The page was closed or another button was chosen: never leave the microphone on.
  abandon() {
    if (this.state === "idle") return;
    this.state = "idle";
    clearInterval(this.timer);
    clearInterval(this.silence);
    removeEventListener("beforeunload", this.warn);
    this.recorder = null;
    this.releaseMicrophone();
    for (const socket of this.sockets) socket.close();
  }
}

const instances = new WeakMap();

export default function (component) {
  const root = component.parentElement;
  if (!instances.has(root)) instances.set(root, new Live(root));
  const live = instances.get(root);
  live.update(component);
  // Streamlit may also clean up between reruns, so check that the element is really gone.
  return () => setTimeout(() => { if (!root.isConnected) live.abandon(); }, 300);
}
