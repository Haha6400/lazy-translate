// Run with: node --test tests/live.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(new URL("../components/live.js", import.meta.url));
const { Transcript, splitLanguages } = await import(`data:text/javascript;base64,${source.toString("base64")}`);

test("a late translation stays with its own sentence", () => {
  const t = new Transcript();
  t.add("text", "Hello everyone.", 1);
  t.add("text", " Today we start.", 3);
  t.add("translation", "Xin chào mọi người.", 4);
  assert.equal(t.settle(5.5), false); // one Vietnamese sentence is still missing
  t.add("translation", " Hôm nay chúng ta bắt đầu.", 6);
  assert.equal(t.settle(8.5), true);
  assert.deepEqual(t.rows, [
    { start: 1, end: 3, text: "Hello everyone.", translation: "Xin chào mọi người." },
    { start: 3, end: 3, text: "Today we start.", translation: "Hôm nay chúng ta bắt đầu." },
  ]);
});

test("two sentences translated as one share a row", () => {
  const t = new Transcript();
  t.add("text", "It costs 3.5 dollars. Really. We should buy it today.", 1);
  t.add("translation", "Nó có giá 3.5 đô la, thật đấy. Chúng ta nên mua nó hôm nay.", 4);
  assert.equal(t.settle(9), true);
  assert.deepEqual(t.rows.map((r) => [r.text, r.translation]), [
    ["It costs 3.5 dollars. Really.", "Nó có giá 3.5 đô la, thật đấy."],
    ["We should buy it today.", "Chúng ta nên mua nó hôm nay."],
  ]);
});

test("non-stop speech is split as it goes, and a merged sentence does not shift the rest", () => {
  const t = new Transcript(), n = 40;
  const en = (i) => `Sentence number ${i} talks about${" something".repeat(i % 4)} new.`;
  const vi = (i) => `Câu số ${i} nói về${" một điều gì đó".repeat(i % 4)} mới.`;
  const events = [];
  for (let i = 0; i < n; i++) {
    events.push([i * 4, "text", ` ${en(i)}`]);
    // sentence 10 and 11 become one Vietnamese sentence
    events.push([i * 4 + 3, "translation", i === 10 ? ` ${vi(i).slice(0, -1)},` : ` ${vi(i)}`]);
  }
  let longest = 0;
  for (const [time, language, text] of events.sort((a, b) => a[0] - b[0])) {
    t.add(language, text, time);
    t.settle(time + 0.1);
    longest = Math.max(longest, t.block?.text.text.length ?? 0);
  }
  t.close();
  assert.ok(longest < 600, `the open block grew to ${longest} characters`);
  assert.equal(t.rows.length, n - 1);
  for (const row of t.rows) {
    assert.deepEqual(row.text.match(/\d+/g), row.translation.match(/\d+/g));
    assert.ok(row.end >= row.start);
  }
  assert.equal(t.rows.map((r) => r.text).join(" "), Array.from({ length: n }, (_, i) => en(i)).join(" "));
});

test("words split across messages are joined, and leftovers are kept on close", () => {
  const t = new Transcript();
  t.add("text", " ", 0);
  assert.equal(t.block, null);
  for (const part of ["Good", " mor", "ning"]) t.add("text", part, 1);
  t.close();
  assert.deepEqual(t.rows, [{ start: 1, end: 1, text: "Good morning", translation: "" }]);
});

test("Japanese is split at 。 and joined without spaces", () => {
  const t = new Transcript("ja-en");
  t.add("text", "おはよう", 1);
  t.add("text", "ございます。今日は機械学習について話します。", 2);
  t.add("text", "質問は最後にお願いします。", 6);
  t.add("translation", "Good morning. Today I will talk about machine learning.", 5);
  t.add("translation", " Please ask questions at the end.", 9);
  assert.equal(t.settle(11.5), true);
  assert.deepEqual(t.rows.map((r) => [r.text, r.translation]), [
    ["おはようございます。", "Good morning."],
    ["今日は機械学習について話します。", "Today I will talk about machine learning."],
    ["質問は最後にお願いします。", "Please ask questions at the end."],
  ]);
});

// Messages recorded from Gemini with computer-generated speech, where every sentence has one translation.
const sessions = JSON.parse(readFileSync(new URL("./fixtures/live-messages.json", import.meta.url)));
for (const [pair, count] of [["en-vi", 12], ["ja-vi", 13], ["ja-en", 13]]) {
  test(`a real ${pair} session is paired sentence by sentence`, () => {
    const t = new Transcript(pair);
    let before = 0;
    for (const [time, part, text] of sessions[pair]) {
      for (let tick = before + 0.25; tick < time; tick += 0.25) t.settle(tick);
      before = time;
      t.add(part, text, time);
    }
    t.close();
    assert.equal(t.rows.length, count);
    for (const row of t.rows) {
      for (const text of [row.text, row.translation]) assert.equal(text.replace("Mr.", "Mr").match(/[.!?。！？]+(?=\s|$|[^\d\s])/gu).length, 1, text);
      if (pair !== "en-vi") assert.doesNotMatch(row.text, /\s/u);
    }
  });
}

test("spaces between Latin words survive in Japanese speech", () => {
  const t = new Transcript("ja-en");
  for (const part of ["これ は Google", " Cloud の", " 話 です 。"]) t.add("text", part, 1);
  t.close();
  assert.equal(t.rows[0].text, "これはGoogle Cloudの話です。");
});

test("a real vi-ja session stays paired while the translation falls further behind", () => {
  const t = new Transcript("vi-ja");
  let before = 0;
  for (const [time, part, text] of sessions["vi-ja"]) {
    for (let tick = before + 0.25; tick < time; tick += 0.25) t.settle(tick);
    before = time;
    t.add(part, text, time);
  }
  t.close();
  const row = (words) => t.rows.find((r) => r.text.includes(words))?.translation ?? "";
  assert.match(row("Tại sao"), /^なぜ/u);
  assert.match(row("thuộc lòng"), /^モデルは何も/u);
  assert.match(row("300 bản"), /300件.*3月/u); // one long sentence became two
  assert.match(row("email"), /メール/u);
  assert.match(row("lắng nghe"), /ご清聴/u);
  assert.ok(t.rows.every((r) => r.text && r.translation));
});

// A conversation: each direction has its own connection, and both hear everything.
function replay(name) {
  const rows = ["vi-ja", "ja-vi"].flatMap((pair) => {
    const t = new Transcript(pair, true);
    let before = 0;
    for (const [time, part, text, language] of sessions[`${name} ${pair}`]) {
      for (let tick = before + 0.25; tick < time; tick += 0.25) t.settle(tick);
      before = time;
      if (part === "text") t.hear(text, language, time);
      else t.add(part, text, time);
    }
    t.close();
    return t.rows.map((row) => ({ ...row, spoken: pair.slice(0, 2) }));
  });
  return rows.sort((a, b) => a.start - b.start);
}

for (const name of ["conversation", "conversation-with-echoes"]) {
  test(`a real ${name} is translated in both directions`, () => {
    const rows = replay(name);
    assert.equal(rows.map((r) => r.spoken).join(" ").replace(/(\w+)( \1)+/g, "$1"), "ja vi ja vi ja vi ja vi ja");
    for (const { spoken, text, translation } of rows) {
      const japanese = /[ぁ-ヿ一-鿿]/u;
      assert.ok(text && translation);
      assert.equal(japanese.test(text), spoken === "ja", text);
      assert.equal(japanese.test(translation), spoken === "vi", translation);
    }
    const row = (words) => rows.find((r) => r.text.includes(words))?.translation ?? "";
    // Not an echo, though ありがとうございます was said just before.
    if (name === "conversation") assert.match(row("em cảm ơn anh"), /^はい、ありがとうございます。/u);
    assert.match(row("Khi nào"), /^いつ始まりますか？$/u);
    assert.match(row("来月の10日"), /10 tháng sau/u);
    assert.match(row("ngân sách"), /予算はいくら/u);
    assert.match(row("通訳"), /phiên dịch/u);
    assert.match(row("Cảm ơn anh, hẹn"), /また来週お会いしましょう。$/u); // the reply isn't added
  });
}

test("mixed speech is split by its letters, and by Gemini's label where they don't tell", () => {
  assert.deepEqual(splitLanguages(" nào?", "ja"), [["vi", " nào?"]]); // the label is late
  assert.deepEqual(splitLanguages(" Vâng, はい 。", "vi"), [["vi", " Vâng, "], ["ja", "はい 。"]]);
  assert.deepEqual(splitLanguages("新しい Google Cloud の", "ja"), [["ja", "新しい Google Cloud の"]]);
  assert.deepEqual(splitLanguages(" 302. Em", "vi"), [["vi", " 302. Em"]]);
});

test("an echo alone makes no row, but speech without a translation is kept", () => {
  const t = new Transcript("vi-ja", true);
  t.hear("明日の会議は何時に始まりますか？", "ja", 1);
  t.add("translation", "明日の会議は何時に始まりますか？", 2);
  assert.deepEqual(t.pending, []);
  t.settle(13);
  assert.deepEqual(t.rows, []);
  t.hear("Chín giờ sáng.", "vi", 14);
  assert.deepEqual(t.pending, [{ start: 14, text: "Chín giờ sáng.", translation: "" }]);
  t.close();
  assert.deepEqual(t.rows, [{ start: 14, end: 14, text: "Chín giờ sáng.", translation: "" }]);
});

test("spaces at the end of a message don't remove the next Japanese letter", () => {
  const t = new Transcript("ja-vi");
  t.add("text", "これは Google ", 1);
  t.add("text", "の 話です。", 1);
  t.close();
  assert.match(t.rows[0].text, /Google ?の話です。$/u);
});

test("turns are shown on their own rows before they are finished", () => {
  const t = new Transcript("vi-ja", true);
  t.hear(" Em tên là Mai.", "vi", 1);
  t.add("translation", "私の名前はマイです。", 2);
  t.hear("わかりました。", "ja", 2.5);
  t.hear(" Có phòng nào rẻ", "vi", 3.5);
  assert.deepEqual(t.rows, []);
  assert.deepEqual(t.pending.map((r) => [r.start, r.text, r.translation]), [
    [1, "Em tên là Mai.", "私の名前はマイです。"], [3.5, "Có phòng nào rẻ", ""]]);
});

test("unclear speech that Gemini labels as another language keeps its text", () => {
  // Recorded: Japanese with a strong Vietnamese accent, labelled as English.
  const vi = new Transcript("vi-ja", true), ja = new Transcript("ja-vi", true);
  for (const t of [vi, ja]) for (const [time, text] of [[25, " Kim"], [26, " Chita"]]) t.hear(text, "en", time);
  vi.add("translation", "キム・チタ。", 27);
  for (const t of [vi, ja]) { for (let time = 27; time < 40; time += 0.25) t.settle(time); t.close(); }
  assert.deepEqual(vi.rows.map((r) => [r.start, r.text, r.translation]), [[25, "Kim Chita", "キム・チタ。"]]);
  assert.deepEqual(ja.rows, []); // shown once, where it was translated
});

test("unclear speech is kept in the direction that translated it", () => {
  const t = new Transcript("ja-vi", true);
  t.hear(" Kara kimasta.", "en", 1);
  t.add("translation", " Kara Kimasta.", 2);
  t.close();
  assert.deepEqual(t.rows.map((r) => [r.text, r.translation]), [["Kara kimasta.", "Kara Kimasta."]]);
});

test("foreign words belong to whoever is speaking", () => {
  const vi = new Transcript("vi-ja", true), ja = new Transcript("ja-vi", true);
  for (const t of [vi, ja]) {
    t.hear(" Google", "en", 1); // at the start of a sentence
    t.hear("の会議です。", "ja", 2);
    t.hear(" Em gửi", "vi", 8);
    t.hear(" file PowerPoint", "en", 9); // in the middle
    t.hear(" cho anh.", "vi", 10);
    t.close();
  }
  assert.deepEqual(vi.rows.map((r) => r.text), ["Em gửi file PowerPoint cho anh."]);
  assert.deepEqual(ja.rows.map((r) => r.text), ["Googleの会議です。"]);
});
