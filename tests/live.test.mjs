// Run with: node --test tests/live.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(new URL("../components/live.js", import.meta.url));
const { Transcript } = await import(`data:text/javascript;base64,${source.toString("base64")}`);

test("a late translation stays with its own sentence", () => {
  const t = new Transcript();
  t.add("en", "Hello everyone.", 1);
  t.add("en", " Today we start.", 3);
  t.add("vi", "Xin chào mọi người.", 4);
  assert.equal(t.settle(5.5), false); // one Vietnamese sentence is still missing
  t.add("vi", " Hôm nay chúng ta bắt đầu.", 6);
  assert.equal(t.settle(7), true);
  assert.deepEqual(t.rows, [
    { start: 1, end: 3, en: "Hello everyone.", vi: "Xin chào mọi người." },
    { start: 3, end: 3, en: "Today we start.", vi: "Hôm nay chúng ta bắt đầu." },
  ]);
});

test("two sentences translated as one share a row", () => {
  const t = new Transcript();
  t.add("en", "It costs 3.5 dollars. Really. We should buy it today.", 1);
  t.add("vi", "Nó có giá 3.5 đô la, thật đấy. Chúng ta nên mua nó hôm nay.", 4);
  assert.equal(t.settle(9), true);
  assert.deepEqual(t.rows.map((r) => [r.en, r.vi]), [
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
    events.push([i * 4, "en", ` ${en(i)}`]);
    // sentence 10 and 11 become one Vietnamese sentence
    events.push([i * 4 + 3, "vi", i === 10 ? ` ${vi(i).slice(0, -1)},` : ` ${vi(i)}`]);
  }
  let longest = 0;
  for (const [time, language, text] of events.sort((a, b) => a[0] - b[0])) {
    t.add(language, text, time);
    t.settle(time + 0.1);
    longest = Math.max(longest, t.block?.en.text.length ?? 0);
  }
  t.close();
  assert.ok(longest < 600, `the open block grew to ${longest} characters`);
  assert.equal(t.rows.length, n - 1);
  for (const row of t.rows) {
    assert.deepEqual(row.en.match(/\d+/g), row.vi.match(/\d+/g));
    assert.ok(row.end >= row.start);
  }
  assert.equal(t.rows.map((r) => r.en).join(" "), Array.from({ length: n }, (_, i) => en(i)).join(" "));
});

test("words split across messages are joined, and leftovers are kept on close", () => {
  const t = new Transcript();
  t.add("en", " ", 0);
  assert.equal(t.block, null);
  for (const part of ["Good", " mor", "ning"]) t.add("en", part, 1);
  t.close();
  assert.deepEqual(t.rows, [{ start: 1, end: 1, en: "Good morning", vi: "" }]);
});
