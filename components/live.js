// Streams the microphone to Gemini Live Translate and shows both languages as they arrive.
// Python supplies a short-lived token when Start is pressed, and gets the transcript on Stop.
// A connection translates into one language only, so a conversation uses two on the same microphone.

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
// A line break is a change of speaker, added by Transcript.
const ENDING = /[.!?…]["'”’)]*(?:\n|(?=\s|$))|[。！？]["'”’」』）)]*\n?|\n/gu;
const isFinished = (text) => /[.!?…。！？]["'”’」』）)]*\s*$/u.test(text);
// Japanese has no spaces between words; two characters count as about one English word.
const countWords = (text) => (text.match(JAPANESE)?.length ?? 0) / 2
  + (text.replace(JAPANESE, " ").match(/[\p{L}\p{N}]+/gu)?.length ?? 0);
const needsSpace = (before, after) => !/[　-鿿！-ﾟ]$/u.test(before)
  && !/^[　-鿿！-ﾟ]/u.test(after);
const joinText = (list) => list.reduce(
  (all, { text }) => all + (all && needsSpace(all, text) ? " " : "") + text, "");

// Gemini puts spaces between Japanese words. Keep only those between Latin words or numbers.
const tidyJapanese = (before, text) => (before.trimEnd().slice(-1) + text)
  .replace(/\s+/gu, (space, at, all) => {
    const isLatin = (c) => /[\p{Script=Latin}\p{N}.,!?%]/u.test(c ?? "");
    const next = all[at + space.length];
    return isLatin(all[at - 1]) && (next === undefined || isLatin(next)) ? " " : "";
  })
  .replace(/([\u3005\u3040-\u30ff\u3400-\u9fff])([?!])/gu, (_, c, mark) => c + (mark === "?" ? "？" : "！"))
  .slice(before.trimEnd().slice(-1).length);

// Split speech that mixes Vietnamese and Japanese into [language, text] parts. The letters decide,
// because Gemini's own label is often late when the speaker changes. It's used for words like "Google".
export function splitLanguages(text, label) {
  const parts = [];
  for (const run of text.match(/[　-〿々぀-ヿ㐀-鿿！-ﾟ]+|[^　-〿々぀-ヿ㐀-鿿！-ﾟ]+/gu) ?? []) {
    const last = parts.at(-1);
    const language = /[　-〿々぀-ヿ㐀-鿿！-ﾟ]/u.test(run) ? "ja"
      : /[\u0300-\u0309\u031b\u0323đ]/iu.test(run.normalize("NFD")) ? "vi"
      : /[\p{L}\p{N}]/u.test(run) ? label ?? last?.[0] : last?.[0] ?? label;
    if (last?.[0] === language) last[1] += run;
    else parts.push([language, run]);
  }
  return parts;
}

// Words, or pairs of Japanese characters, to see how much two texts have in common.
function units(text) {
  const japanese = (text.match(JAPANESE) ?? []).join("");
  const words = text.replace(JAPANESE, " ").normalize("NFC").toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
  return new Set([...words, ...(japanese.length === 1 ? [japanese] : Array.from(japanese.slice(1), (c, i) => japanese[i] + c))]);
}

// Split a stream into sentences. `marks` says when each part of the text arrived.
function sentences({ text, marks }, includeUnfinished = true) {
  const ends = [...text.matchAll(ENDING)].map((m) => m.index + m[0].length)
    .filter((to) => !/\b(Mr|Mrs|Ms|Dr|Prof|vs|No)\.$/u.test(text.slice(0, to)));
  if (includeUnfinished && text.slice(ends.at(-1) ?? 0).trim()) ends.push(text.length);
  const mark = (at) => marks.findLast(([offset]) => offset <= at) ?? [0, 0];
  let from = 0;
  return ends.map((to) => {
    const start = from + text.slice(from, to).search(/\S/u);
    from = to;
    return { text: text.slice(start, to).trimEnd(), endsTurn: text[to - 1] === "\n", to, start: mark(start)[1], end: mark(to - 1)[1], busySince: mark(start)[2] };
  });
}

// Pair the sentences of both languages by length, timing, questions and numbers. One sentence may be translated
// as two or three, or the other way round. The delay may grow during long speech, so each pair
// is compared with the delay of the pair before it.
// Returns groups as [source from, source to, translation from, translation to, delay].
// In a conversation, a sentence may also have no translation, and an echo (see Transcript) no source.
const SHAPES = [[1, 1, 0], [1, 2, 1], [2, 1, 1], [2, 2, 1.5], [1, 3, 2], [3, 1, 2]];
const CONVERSATION_SHAPES = [...SHAPES, [1, 0, 5], [0, 1, 1.5]];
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

export function align(source, translated, pair, allSource = true, startDelay = TYPICAL_DELAY,
  conversation = false, afterTurn = false) {
  const shapes = conversation ? CONVERSATION_SHAPES : SHAPES;
  const best = Array.from({ length: source.length + 1 }, () => Array(translated.length + 1).fill(null));
  best[0][0] = { cost: 0, delay: startDelay };
  for (let i = 0; i <= source.length; i++) {
    for (let j = 0; j <= translated.length; j++) {
      if (!best[i][j]) continue;
      for (const [di, dj, penalty] of shapes) {
        const x = i + di, y = j + dj;
        if (x > source.length || y > translated.length) continue;
        if (!di || !dj) {
          if (!di && !translated[j].echo) continue;
          const cost = best[i][j].cost + penalty + (di ? 0 : 2 * (1 - translated[j].echo));
          if (!best[x][y] || cost < best[x][y].cost) {
            const { delay, held = 0 } = best[i][j];
            // An echo may hold up the sentences after it, for as long as it takes to say.
            best[x][y] = { cost, delay, held: held + (di ? 0 : translated[j].end - translated[j].start), i, j };
          }
          continue;
        }
        const said = joinText(source.slice(i, x)), result = joinText(translated.slice(j, y));
        const ratio = Math.log((countWords(result) + 1) / (countWords(said) * WORD_RATIO[pair] + 1));
        const delay = translated[y - 1].end - source[x - 1].end;
        const { delay: before, held = 0 } = best[i][j];
        // While the other person spoke, the translation may have caught up.
        const least = (i ? source[i - 1].endsTurn : afterTurn) ? Math.min(before, TYPICAL_DELAY) : before;
        const change = (delay - Math.max(least, Math.min(before + held, delay))) / 2;
        const tooEarly = Math.min(0, delay + 0.5); // a translation can't end before the speech
        const turns = source.slice(i, x - 1).filter(({ endsTurn }) => endsTurn).length;
        const echoes = translated.slice(j, y).reduce((sum, { echo = 0 }) => sum + echo ** 2, 0); // weak ones hardly count
        const cost = best[i][j].cost + penalty + 3 * turns + 1.5 * echoes + 2 * ratio ** 2 + change ** 2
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
    const { i, j, delay } = best[x][y];
    groups.unshift([i, x, j, y, delay]);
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
  afterTurn = false; // the last finished row was followed by the other speaker

  // `conversation`: the target language is spoken too. Gemini should stay silent for it, but sometimes
  // echoes it. What was heard in that language is kept, to recognize those echoes.
  constructor(pair = "en-vi", conversation = false) {
    this.pair = pair;
    this.heard = conversation ? [] : null;
    this.interrupted = false; // the other language was heard since the last speech
  }

  // Add what was said. In a conversation, only the part in this transcript's own language.
  hear(text, label, time) {
    if (!this.heard) return this.add("text", text, time);
    const languages = this.pair.split("-");
    for (let [language, part] of splitLanguages(text, label)) {
      const { unsure } = this;
      if (!languages.includes(language)) {
        // Unclear speech and foreign words get another label, such as English. They belong to whoever is speaking.
        if (time - this.speaker?.time < 3) language = this.speaker.language;
        else {
          if (part.trim()) this.unsure = { start: unsure?.start ?? time, end: time, text: (unsure?.text ?? "") + part };
          continue;
        }
      } else if (unsure) {
        if (time - unsure.end < 3) part = unsure.text + part;
        else this.keepUnsure();
        this.unsure = null;
      }
      this.speaker = { language, time };
      if (language === languages[0]) this.add("text", part, time);
      else if (part.trim()) {
        if (!this.interrupted || !this.turn) this.turn = {};
        this.turn.end = time;
        this.heard.push({ time, text: part, turn: this.turn });
        if (this.heard.length > 300) this.heard.shift();
        this.interrupted = true;
      }
    }
  }

  // Never lose speech that neither speaker claimed. Both transcripts of a conversation hear it, so it's kept
  // where it was translated. Vietnamese also keeps it without a translation, since it's written in the same letters.
  keepUnsure() {
    const { unsure, block } = this;
    this.unsure = null;
    const translated = block?.translation.text.trim() && !block.text.text.trim();
    if (!unsure || !(translated || this.pair.startsWith("vi"))) return false;
    this.add("text", unsure.text, unsure.start);
    this.block.start = Math.min(this.block.start, unsure.start);
    return true;
  }

  heardBetween(from, to) { return this.heard.filter(({ time }) => time > from && time <= to); }

  // The sentences of the translation. `echo` is how surely one repeats what was heard: 0 to 1.
  // Gemini echoes at once, unless it's still busy talking. So the same words after a pause are a translation.
  translated(includeUnfinished = true) {
    const list = sentences(this.block.translation, includeUnfinished);
    if (!this.heard) return list;
    return list.map((sentence) => {
      const nearby = units(this.heardBetween(sentence.start - 10, sentence.end + 0.5)
        .filter(({ turn }) => turn.end > sentence.busySince - 2).map(({ text }) => text).join(""));
      const own = [...units(sentence.text)];
      const common = own.filter((unit) => nearby.has(unit)).length / own.length;
      return { ...sentence, echo: common >= 0.6 ? common * Math.min(own.length / 6, 1) : 0 }; // short ones match by chance
    });
  }

  // The unfinished rows. In a conversation, each turn already gets its own, though the pairs may still change.
  get pending() {
    const { block } = this;
    if (!block) return [];
    if (!this.heard) return [{ start: block.start, text: block.text.text, translation: block.translation.text }];
    const source = sentences(block.text), translated = this.translated();
    if (!source.length) return []; // an echo, or the speech is about to arrive
    const groups = this.align(source, translated, false) ?? [[0, 1, 0, translated.length]];
    const waiting = source.slice(groups.at(-1)?.[1] ?? 0);
    return [...this.toRows(source, translated, groups), ...waiting.map(({ start, text }) => ({ start, text, translation: "" }))];
  }

  add(part, text, time) {
    if (!this.block) {
      if (!text.trim()) return;
      this.block = { start: time, end: time, text: { text: "", marks: [] }, translation: { text: "", marks: [] } };
    }
    const stream = this.block[part];
    if (this.heard) {
      // Never join two turns into one sentence. The translation is late, so there a pause is needed too.
      const last = stream.marks.at(-1)?.[1];
      const turned = part === "text" ? this.interrupted : time - last > 2.5 && this.heardBetween(last, time).length;
      if (turned && stream.text.trim()) stream.text += "\n";
      if (part === "text") this.interrupted = false;
    }
    if (this.pair.split("-")[part === "text" ? 0 : 1] === "ja") text = tidyJapanese(stream.text, text);
    if (part === "translation") {
      if (!(time - this.lastTranslation < 2.5)) this.busySince = time;
      this.lastTranslation = time;
    }
    stream.marks.push([stream.text.length, time, this.busySince]);
    stream.text += text;
    this.block.end = Math.max(this.block.end, time);
  }

  // Move whatever is complete into rows. Returns true if anything changed.
  settle(time) {
    if (time - this.unsure?.end > 3 && this.keepUnsure()) return true;
    const block = this.block;
    if (!block) return false;
    const quiet = time - block.end;
    const { text: source, translation: translated } = block;
    const matched = isFinished(source.text) && isFinished(translated.text)
      && sentences(source).length === this.translated().filter(({ echo }) => !echo).length;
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
    const from = sentences(source, false), to = this.translated(false);
    if (to.length < OPEN_ROWS + 3) return false;
    const groups = this.align(from, to, false)?.slice(0, -OPEN_ROWS);
    // Its translation may still be arriving, so the last spoken sentence always stays open.
    while (groups?.length && groups.at(-1)[1] === from.length) groups.pop();
    if (!groups?.length) return false;
    this.rows.push(...this.toRows(from, to, groups));
    const [, lastSource, , lastTranslated, delay] = groups.at(-1);
    this.delay = delay;
    this.afterTurn = from[lastSource - 1]?.endsTurn ?? false;
    for (const [stream, cut] of [[source, from[lastSource - 1]?.to], [translated, to[lastTranslated - 1]?.to]]) {
      if (!cut) continue;
      const before = stream.marks.findLast(([offset]) => offset <= cut);
      stream.marks = [[0, ...before.slice(1)], ...stream.marks.filter(([offset]) => offset > cut)
        .map(([offset, ...times]) => [offset - cut, ...times])];
      stream.text = stream.text.slice(cut);
    }
    this.block.start = from[lastSource]?.start ?? this.block.end;
    return true;
  }

  align(source, translated, allSource) {
    return align(source, translated, this.pair, allSource, this.delay, !!this.heard, this.afterTurn);
  }

  close() {
    this.keepUnsure();
    const block = this.block;
    if (!block) return;
    const source = sentences(block.text), translated = this.translated();
    this.block = null;
    // In a conversation, a translation without speech is an echo.
    if (this.heard && !source.length && this.heardBetween(block.start - 6, block.end).length) return;
    const groups = source.length && translated.length ? this.align(source, translated, true) : null;
    this.afterTurn = false;
    this.delay = TYPICAL_DELAY; // after a pause the translation has caught up
    if (groups) this.rows.push(...this.toRows(source, translated, groups));
    else this.rows.push({ start: block.start, end: block.end,
      text: joinText(source), translation: joinText(translated.filter(({ echo }) => !echo)) });
  }

  toRows(source, translated, groups) {
    return groups.filter(([i, x]) => i < x).map(([i, x, j, y]) => ({ // the others are echoes
      start: source[i].start, end: Math.max(source[x]?.start ?? source[x - 1].end, source[i].start),
      text: joinText(source.slice(i, x)), translation: joinText(translated.slice(j, y)) }));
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

// One connection to Gemini, translating into one language. It reconnects by itself.
class Link {
  socket = null; // the open connection that speech goes to
  sockets = new Set();
  waiting = []; // speech that couldn't be sent yet
  failures = 0;
  connecting = false;

  constructor(live, { token, setup, spoken, target }, conversation) {
    Object.assign(this, { live, token, setup, spoken, target });
    this.transcript = new Transcript(`${spoken}-${target}`, conversation);
  }

  get active() { return this.live.state === "live" || this.live.state === "starting"; }

  push(samples) {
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
    const socket = new WebSocket(`${this.live.session.url}?access_token=${encodeURIComponent(this.token)}`);
    socket.binaryType = "arraybuffer"; // Gemini sends JSON in binary frames
    this.sockets.add(socket);
    const heard = new Set(); // what this connection has sent: text, translation
    const giveUp = setTimeout(() => socket.close(), 15000);
    socket.onopen = () => socket.send(JSON.stringify({ setup: this.setup }));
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
        this.live.connected();
        this.flush();
      }
      const content = message.serverContent;
      if (content?.inputTranscription?.text) this.onText("text", content.inputTranscription, heard);
      if (content?.outputTranscription?.text) this.onText("translation", content.outputTranscription, heard);
      if (message.goAway && socket === this.socket && !this.connecting && this.live.state === "live") this.connect();
    };
    socket.onclose = () => {
      clearTimeout(giveUp);
      this.sockets.delete(socket);
      const current = socket === this.socket;
      if (current) this.socket = null;
      else if (this.socket || !this.connecting) return; // an old connection that was replaced
      this.connecting = false;
      if (!this.active) return;
      if (++this.failures >= MAX_FAILURES) {
        this.live.stop("The connection to Gemini was lost. Its usage limit may be reached; try again later.");
        return;
      }
      setTimeout(() => {
        if (this.active && !this.socket && !this.connecting) this.connect();
      }, 500 * 2 ** this.failures);
    };
  }

  onText(part, { text, languageCode }, heard) {
    if (this.live.state === "idle") return;
    this.failures = 0;
    this.live.lastText = performance.now();
    // A new connection starts without a space, so don't glue it to the last word.
    const before = this.transcript.block?.[part].text ?? "";
    const glued = !heard.has(part) && before && needsSpace(before, text) && !/^\s/u.test(text);
    const spaced = (glued ? " " : "") + text;
    if (part === "text") this.transcript.hear(spaced, languageCode?.slice(0, 2), this.live.now());
    else this.transcript.add(part, spaced, this.live.now());
    heard.add(part);
    this.live.draw();
  }

  close() {
    for (const socket of this.sockets) socket.close();
    this.socket = null;
  }
}

class Live {
  links = []; // one, or two for a conversation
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
    const conversation = session.links.length > 1;
    this.links = session.links.map((link) => new Link(this, link, conversation));
    this.$("rows").classList.toggle("conversation", conversation);
    for (const samples of this.early.splice(0)) for (const link of this.links) link.push(samples);
    for (const link of this.links) link.connect();
  }

  // Called when a link is ready. Speech waits in the links until then.
  connected() {
    if (this.state === "starting" && this.links.every(({ socket }) => socket)) this.state = "live";
  }

  async start() {
    if (this.state !== "idle") return;
    this.state = "starting";
    this.id = crypto.randomUUID();
    this.session = null;
    this.links = [];
    this.early = [];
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
    if (this.links.length) for (const link of this.links) link.push(samples);
    else this.early.push(samples); // still waiting for the token
  }

  tick() {
    if (this.links.filter(({ transcript }) => transcript.settle(this.now())).length) this.draw();
    if (this.state === "live") this.show(this.links.every(({ socket }) => socket) ? `Listening · ${clock(this.now())}` : "Reconnecting…");
    if (this.state === "live" && this.now() > this.session.maxMinutes * 60) {
      this.stop(`Stopped after ${this.session.maxMinutes} minutes, the longest session allowed.`);
    }
    if (this.state === "stopping") {
      const now = performance.now(), waited = now - this.stoppedAt;
      const quiet = now - Math.max(this.lastText ?? 0, this.stoppedAt);
      if (quiet > 3000 || waited > 12000 || this.links.every((link) => !link.sockets.size && !link.connecting)) this.finish(this.reason);
    }
  }

  draw() {
    const box = this.$("rows");
    const follow = box.hidden || box.scrollHeight - box.scrollTop - box.clientHeight < 60;
    box.hidden = false;
    // Finished rows never change, so only new ones and the growing ones are drawn.
    this.pending?.forEach((row) => row.remove());
    for (const link of this.links) {
      const { rows } = link.transcript;
      for (link.drawn ??= 0; link.drawn < rows.length; link.drawn++) this.insert(rows[link.drawn], link);
    }
    this.pending = this.links.flatMap((link) => link.transcript.pending.map((row) => this.insert(row, link)));
    if (follow) box.scrollTop = box.scrollHeight;
  }

  // Put a row in its place by time: in a conversation, one direction may finish before the other.
  insert(data, link) {
    const box = this.$("rows"), row = this.row(data, link);
    let after = box.lastElementChild;
    while (after && after.start > data.start) after = after.previousElementSibling;
    if (after) after.after(row);
    else box.prepend(row);
    row.start = data.start;
    return row;
  }

  row({ start, text, translation }, { spoken, target }) {
    const row = document.createElement("div");
    row.className = "row";
    const cells = [["text", text || "[unclear]", spoken], ["translation", translation || "…", target]];
    // In a conversation, each language keeps its own column.
    if (this.links[0].spoken !== spoken) cells.reverse();
    for (const [name, content, lang] of [["time", clock(start)], ...cells]) {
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
    for (const link of this.links) link.flush();
    // Gemini only keeps translating while audio arrives, so send silence until it has caught up.
    this.silence = setInterval(() => this.links.forEach((link) => link.sendAudio(link.socket, SILENCE)), 100);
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
    const rows = this.links.flatMap((link) => {
      link.close();
      link.transcript.close();
      return link.transcript.rows.map((row) => ({ ...row, spoken: link.spoken }));
    }).sort((a, b) => a.start - b.start);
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
    for (const link of this.links) link.close();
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
