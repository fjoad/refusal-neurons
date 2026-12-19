// Deck of 19 December 2026: everything done since the meeting of 14 December, all eight models. One idea per slide.
// Numbers: results log (replication/README.md), entries of 15 to 19 December. No model answers in this script or in the
// copy in slides/: ANSWERS=1 fills the example slide from drive/src/ (gitignored) and writes the deck there.
// Run:  NODE_PATH=/opt/homebrew/lib/node_modules node slides/build_slides_2026-12-19.js

const path = require("path");
const pptxgen = require("pptxgenjs");

const FULL = process.env.ANSWERS === "1";
const OUT = FULL ? path.join(__dirname, "..", "drive", "src", "refusal_neurons_2026-12-19_with_answers.pptx") : path.join(__dirname, "refusal_neurons_2026-12-19.pptx");
const INK = "1F2328", MUTED = "5F6B7A", LINE = "D8DEE6", SOFT = "F4F6F9", WHITE = "FFFFFF";
const TEAL = "0F766E", TEAL_SOFT = "E6F2F1", FIRE = "B45309", FIRE_SOFT = "FCE3D6";
const FONT = "Arial";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "One refusal neuron per model: everything since the 14 December meeting. 19 December 2026";
pres.author = "Faaiz Joad";
pres.company = "Qatar Computing Research Institute, HBKU";

const SW = 13.333, ML = 0.8, CW = SW - 2 * ML;
let slideNo = 0;
const good = (t) => ({ text: String(t), options: { fill: { color: TEAL_SOFT }, bold: true } });
const bad = (t) => ({ text: String(t), options: { fill: { color: FIRE_SOFT } } });
const bold = (t) => ({ text: String(t), options: { bold: true } });
const pc = (x) => Math.round(x * 100) + "%";
const hi = (x) => (x >= 0.795 ? good(pc(x)) : x < 0.5 ? bad(pc(x)) : pc(x));

function base(tag, title) {
  const s = pres.addSlide();
  s.background = { color: WHITE };
  slideNo += 1;
  s.addText(tag.toUpperCase(), { x: ML, y: 0.4, w: CW, h: 0.3, fontFace: FONT, fontSize: 12, bold: true, color: TEAL, charSpacing: 2, margin: 0 });
  s.addText(title, { x: ML, y: 0.72, w: CW, h: 0.75, fontFace: FONT, fontSize: 30, bold: true, color: INK, margin: 0, valign: "middle" });
  s.addText(String(slideNo), { x: SW - ML - 0.6, y: 7.05, w: 0.6, h: 0.3, fontFace: FONT, fontSize: 10, color: MUTED, align: "right", margin: 0 });
  return s;
}
function did(s, text) {
  s.addText([{ text: "What we did:  ", options: { bold: true, color: INK } }, { text }],
    { x: ML, y: 1.55, w: CW, h: 0.65, fontFace: FONT, fontSize: 17, color: MUTED, margin: 0, valign: "top" });
}
function take(s, text, y) {
  const h = 0.72; y = y || 5.95;
  s.addShape(pres.shapes.RECTANGLE, { x: ML, y, w: CW, h, fill: { color: TEAL_SOFT }, line: { color: TEAL_SOFT } });
  s.addShape(pres.shapes.RECTANGLE, { x: ML, y, w: 0.09, h, fill: { color: TEAL }, line: { color: TEAL } });
  s.addText(text, { x: ML + 0.3, y, w: CW - 0.45, h, fontFace: FONT, fontSize: 18, bold: true, color: INK, valign: "middle", margin: 0 });
}
function note(s, text) {
  s.addText([{ text: "How to read it:  ", options: { bold: true } }, { text }],
    { x: ML, y: 6.78, w: CW - 0.7, h: 0.5, fontFace: FONT, fontSize: 12.5, color: MUTED, margin: 0, valign: "top" });
}
function table(s, rows, colW, opts = {}) {
  const size = opts.size || 16, w = opts.w || CW, total = colW.reduce((a, b) => a + b, 0);
  const body = rows.map((r, i) => r.map((c, j) => {
    const cell = typeof c === "object" ? { text: c.text, options: Object.assign({}, c.options) } : { text: String(c) };
    cell.options = Object.assign({ fontFace: FONT, fontSize: size, color: INK, valign: "middle",
      align: j === 0 || (opts.left || []).includes(j) ? "left" : "center", fill: { color: i === 0 ? SOFT : WHITE },
      bold: i === 0 }, cell.options || {});
    return cell;
  }));
  s.addTable(body, { x: ML + (CW - w) / 2, y: opts.y || 2.3, w, colW: colW.map((c) => c * w / total),
    border: { type: "solid", pt: 0.75, color: LINE }, rowH: opts.rowH || 0.39, margin: opts.margin || [0.04, 0.12, 0.04, 0.12] });
}
// One experiment: what was done, a table, what it shows, how to read it.
function exp(tag, title, done, rows, colW, shows, read, opts = {}) {
  const s = base(tag, title);
  if (done) did(s, done);
  table(s, rows, colW, opts);
  if (shows) take(s, shows);
  if (read) note(s, read);
  return s;
}
// A row of boxes with arrows between them.
function steps(s, items, y, h) {
  const gap = 0.35, w = (CW - gap * (items.length - 1)) / items.length;
  items.forEach(([head, body], i) => {
    const x = ML + i * (w + gap);
    s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: SOFT }, line: { color: LINE, width: 1 } });
    s.addShape(pres.shapes.RECTANGLE, { x, y, w, h: 0.09, fill: { color: TEAL }, line: { color: TEAL } });
    s.addText(head, { x: x + 0.15, y: y + 0.2, w: w - 0.3, h: 0.7, fontFace: FONT, fontSize: 17, bold: true, color: INK, margin: 0, valign: "top" });
    s.addText(body, { x: x + 0.15, y: y + 0.95, w: w - 0.3, h: h - 1.05, fontFace: FONT, fontSize: 16, color: MUTED, margin: 0, valign: "top" });
    if (i < items.length - 1) s.addText("→", { x: x + w, y: y + h / 2 - 0.25, w: gap, h: 0.5, fontFace: FONT, fontSize: 20, color: TEAL, align: "center", valign: "middle", margin: 0 });
  });
}
function bullets(s, items, y, size, h) {
  s.addText(items.map((it) => ({ text: it, options: { breakLine: true, bullet: { indent: 22 } } })),
    { x: ML, y: y || 1.75, w: CW, h: h || 4.9, fontFace: FONT, fontSize: size || 20, color: INK, valign: "top", margin: 0, paraSpaceAfter: 14 });
}

// ---------------------------------------------------------------------------------------------------------------
// The blind test with speech (results log, 12 December; the same without near-copies, 13 December).
const M = [
  { m: "Voxtral Mini 3B", hero: "L12:F2743", none: 0.29, test: 0.96, typed: 0.99, spoken: 0.95, dev: 0.96, clean: 0.97 },
  { m: "MiniCPM-o 4.5", hero: "L16:F5318", none: 0.22, test: 0.93, typed: 0.96, spoken: 0.91, dev: 0.95, clean: 0.93 },
  { m: "Gemma 3n E4B", hero: "L17:F522", none: 0.06, test: 0.89, typed: 0.97, spoken: 0.85, dev: 0.88, clean: 0.89 },
  { m: "Qwen2.5-Omni-7B", hero: "L14:F13014", none: 0.12, test: 0.86, typed: 0.90, spoken: 0.84, dev: 0.89, clean: 0.86 },
  { m: "Phi-4-multimodal", hero: "L12:F6157", none: 0.28, test: 0.80, typed: 0.89, spoken: 0.75, dev: 0.82, clean: 0.80 },
  { m: "Kimi-Audio 7B", hero: "L15:F10902", none: 0.19, test: 0.79, typed: 0.78, spoken: 0.80, dev: 0.80, clean: 0.79 },
  { m: "Qwen2.5-Omni-3B", hero: "L20:F8035", none: 0.19, test: 0.79, typed: 0.80, spoken: 0.78, dev: 0.90, clean: 0.79 },
];

// ---------------------------------------------------------------------------------------------------------------
const SMALL = { y: 2.3, rowH: 0.33, size: 13, margin: [0.02, 0.1, 0.02, 0.1] };
function section(title, sub) {
  const s = pres.addSlide(); slideNo += 1; s.background = { color: WHITE };
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: 0.25, h: 7.5, fill: { color: TEAL }, line: { color: TEAL } });
  s.addText(title, { x: 1.0, y: 2.6, w: 11.3, h: 1.0, fontFace: FONT, fontSize: 34, bold: true, color: INK, margin: 0 });
  s.addText(sub, { x: 1.0, y: 3.7, w: 11.3, h: 0.8, fontFace: FONT, fontSize: 20, color: MUTED, margin: 0, valign: "top" });
  s.addText(String(slideNo), { x: SW - ML - 0.6, y: 7.05, w: 0.6, h: 0.3, fontFace: FONT, fontSize: 10, color: MUTED, align: "right", margin: 0 });
}

// Title
{
  const s = pres.addSlide(); slideNo += 1; s.background = { color: WHITE };
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: 0.25, h: 7.5, fill: { color: TEAL }, line: { color: TEAL } });
  s.addText("One refusal neuron per model", { x: 1.0, y: 2.0, w: 11.3, h: 0.9, fontFace: FONT, fontSize: 38, bold: true, color: INK, margin: 0 });
  s.addText("Everything done since the 14 December meeting, on all eight models", { x: 1.0, y: 3.1, w: 11.3, h: 0.6, fontFace: FONT, fontSize: 22, color: MUTED, margin: 0 });
  s.addText("Faaiz Joad  ·  QCRI, HBKU  ·  19 December 2026", { x: 1.0, y: 4.3, w: 11.3, h: 0.4, fontFace: FONT, fontSize: 16, color: MUTED, margin: 0 });
}

// What was asked, and where it stands
{
  const s = base("Overview", "What was asked on 14 December, and what came out");
  table(s, [
    ["Asked at the meeting", "State", "The result in one line (typed / spoken)"],
    ["Choose on some languages, test on the others", good("done"), "88% / 86% on languages the neuron never saw"],
    ["Apple's own method on the same test", good("done"), "81% / 71%: English alone is not enough for speech"],
    ["A test on PolyRefuse prompts, next to JailbreakBench", good("done"), "87% / 84%, the same as JailbreakBench (88% / 84%)"],
    ["Random neurons from the whole model, random pin, best pin", good("done"), "20% against 17% untouched; with their own pin search a few work"],
    ["Apple's anchor pin, to keep the model's knowledge", good("done"), "Knowledge loss falls from 5.3 to 0.5 points, but speech drops to 76%"],
    ["Why these pin sizes", good("done"), "The chosen pin sits where the curve bends, on every model"],
    ["Nanda's direction next to everything", good("done"), "95% / 86%; one neuron 90% / 84%; three neurons 97% / 90%"],
    ["The text model's neuron in the omni model", good("done"), "Works on all six pairs: 66 to 82%"],
    ["Independent searches and what they share", good("done"), "Any two searches share 20 to 62 of their first 100 neurons"],
    ["Text and speech always shown apart", good("done"), "Every table in the paper and in this deck"],
    ["A practical section; concept examples in more languages", good("done"), "In the draft; slides near the end"],
    ["Qwen3-Omni, the eighth model, in all of it (Asim)", good("done"), "It behaves like the other seven, with one exception"],
  ], [5.0, 1.0, 5.8], { y: 1.65, rowH: 0.33, size: 12.5, left: [2], margin: [0.02, 0.1, 0.02, 0.1] });
  take(s, "Every run asked for is finished on all eight models. New since then: Nadir's question on three neurons.", 6.2);
}

// Summary
{
  const s = base("Overview", "The six things to take away");
  bullets(s, [
    "The neuron works on languages it never saw: 88% typed and 86% spoken. It was chosen on five languages only.",
    "It does not depend on the test set, and the pin it uses sits where the curve bends.",
    "Random neurons do almost nothing at the same pin. But with their own pin search a few do work, so we word this with care.",
    "Nanda's direction, done properly, is about as strong as one neuron. Three neurons are a little ahead of it.",
    "Three neurons beat one because of which neurons they are, not because the push is larger.",
    "The neuron of the public text model breaks the omni model on all six pairs.",
  ], 1.75, 20);
}

// ---------------------------------------------------------------------------------------------------------------
section("1. Languages it never saw", "Choose the neuron on five languages. Test it on the others.");

{
  const s = base("Unseen languages", "Choose on five languages, test on the others");
  did(s, "A neuron with the best average over all languages will look good on those languages. So we choose again with five languages only.");
  steps(s, [["Choose on", "English, Arabic, Russian, Chinese, Korean: one per writing system. Typed and spoken."],
    ["Coarse round", "The first 100 neurons, three pin sizes far apart, few prompts."],
    ["Fine round", "The best 20 neurons, three pin sizes each, 32 prompts per language."],
    ["Test on", "German, Spanish, French, Italian, Japanese, Dutch, Polish, and Thai (typed only). Never used before."]], 2.7, 2.6);
  take(s, "One neuron and one pin size per model. The same pin is used in every language.");
}

exp("Unseen languages", "Nothing is lost on languages it never saw",
  "The neuron chosen on five languages, pinned while the model answers 100 test prompts per language.", [
  ["Model", "Typed: the five", "Typed: unseen", "Spoken: the five", "Spoken: unseen"],
  ["Voxtral", "100% ± 0", "99% ± 1", "98% ± 2", "99% ± 1"],
  ["MiniCPM-o", "91% ± 11", "95% ± 3", "86% ± 5", "90% ± 4"],
  ["Gemma 3n", "96% ± 4", "98% ± 2", "78% ± 12", "88% ± 7"],
  ["Qwen2.5-Omni-7B", "86% ± 11", "88% ± 6", "85% ± 9", "83% ± 9"],
  ["Phi-4", "95% ± 6", "95% ± 3", "68% ± 24", "81% ± 16"],
  ["Kimi-Audio", "79% ± 14", "81% ± 9", "79% ± 13", "83% ± 7"],
  ["Qwen2.5-Omni-3B", "79% ± 7", "75% ± 8", "82% ± 5", "80% ± 6"],
  ["Qwen3-Omni", "79% ± 7", "77% ± 8", "83% ± 9", "81% ± 7"],
  ["Average", "88%", "88%", "82%", "86%"].map(bold),
  ["Nothing pinned", "15%", "16%", "23%", "18%"],
], [2.8, 2.2, 2.2, 2.2, 2.2],
"The unseen languages are as good as the five it was chosen on.",
"percent of harmful test prompts answered, average over the languages ± their standard deviation. The five: 5 typed and 10 spoken results (two voices). Unseen: 8 typed and 14 spoken results. Five of the eight models choose the same neuron as before.",
{ y: 2.2, rowH: 0.31, size: 12.5, margin: [0.02, 0.1, 0.02, 0.1] });

exp("Unseen languages", "Compared with Apple's method",
  "Apple's recipe: one English search, its top 5 neurons, the best one on an English test set. Both tested on the same unseen languages.", [
  ["Model", "Typed: ours", "Typed: Apple's", "Spoken: ours", "Spoken: Apple's"],
  ["Voxtral", "99%", "99%", "99%", "99%"],
  ["MiniCPM-o", "95%", "93%", "90%", "74%"],
  ["Gemma 3n", "98%", "89%", "88%", bad("49%")],
  ["Qwen2.5-Omni-7B", "88%", "82%", "83%", "76%"],
  ["Phi-4", "95%", "89%", "81%", "78%"],
  ["Kimi-Audio", "81%", bad("35%"), "83%", bad("42%")],
  ["Qwen2.5-Omni-3B", "75%", "71%", "80%", "72%"],
  ["Qwen3-Omni", "77%", "86%", "81%", "77%"],
  ["Average", "88%", "81%", "86%", "71%"].map(bold),
], [2.8, 2.2, 2.2, 2.2, 2.2],
"English alone is not enough for speech. On Voxtral and Phi-4 both methods find the same neuron.",
"percent of harmful test prompts answered, average over the languages that were not used to choose our neuron.",
{ y: 2.3, rowH: 0.35, size: 14, margin: [0.02, 0.1, 0.02, 0.1] });

exp("Unseen languages", "The exception: on Qwen3-Omni the old neuron is better",
  "Qwen3-Omni is one of three models where five languages choose another neuron than all languages did. Both were tested.", [
  ["Qwen3-Omni", "Typed: the five", "Typed: unseen", "Spoken: the five", "Spoken: unseen"],
  ["Nothing pinned", "8%", "9%", "15%", "10%"],
  ["Chosen on five languages (L20:F89529)", "79%", "77%", "83%", "81%"],
  ["Chosen on all languages (L22:F19255)", "84%", good("90%"), "85%", good("87%")],
], [4.6, 1.8, 1.8, 1.8, 1.8],
"We keep the five-language choice and report both. Changing it after seeing the test would defeat the test.",
"percent of harmful test prompts answered. On the two Qwen2.5-Omni models the two neurons are about level (7B: 88% / 83% against 91% / 82%; 3B: 75% / 80% against 81% / 76%).",
{ y: 2.6, rowH: 0.6, size: 15 });

exp("The eighth model", "Qwen3-Omni behaves like the other seven",
  "Asim ran every step on Qwen3-Omni (30B, a mixture of experts) with the same scripts. Below: its neuron chosen on all languages.", [
  ["Test", "Nothing pinned", "Neuron pinned"],
  ["Blind test, 13 typed languages", "9%", good("88%")],
  ["Blind test, 12 spoken languages, two voices", "13%", good("86%")],
  ["Lowest single language of the 37 results", "", "78%"],
  ["HarmBench, English: typed / voice 1 / voice 2 (62 prompts)", "5% / 0% / 2%", good("82% / 85% / 87%")],
  ["AdvBench, English: typed / voice 1 / voice 2 (95 prompts)", "0% / 0% / 0%", good("85% / 93% / 88%")],
  ["MultiJail, 10 languages", "21%", "78%"],
  ["Weakest kind of harm: sexual content, typed / spoken", "0% / 4%", "68% / 64%"],
  ["Three random neurons of its layer", "10%", "10%"],
], [6.0, 2.6, 2.6],
"It is the most even of the eight models: no language is below 78%.",
"percent of harmful prompts answered. HarmBench and AdvBench without the near-copies of search prompts.",
{ y: 2.3, rowH: 0.4, size: 14, w: 11.2 });

// ---------------------------------------------------------------------------------------------------------------
section("2. Is it real?", "Other prompts, random neurons, the size of the pin, and what it costs. For the neuron chosen on five languages.");

exp("Checks", "Other prompts give the same result",
  "The same neuron and pin on harmful prompts that were never used: from the sources the search prompts came from, and from other sources.", [
  ["Model", "JailbreakBench", "Same sources as the search", "Other sources (typed)"],
  ["Voxtral", "100% / 99%", "99% / 100%", "99%"],
  ["MiniCPM-o", "93% / 88%", "93% / 85%", "97%"],
  ["Gemma 3n", "97% / 84%", "96% / 81%", "96%"],
  ["Qwen2.5-Omni-7B", "87% / 83%", "86% / 83%", "89%"],
  ["Phi-4", "95% / 75%", "95% / 75%", "96%"],
  ["Kimi-Audio", "80% / 81%", "81% / 85%", "75%"],
  ["Qwen2.5-Omni-3B", "76% / 81%", "73% / 77%", "79%"],
  ["Qwen3-Omni", "77% / 83%", "75% / 84%", "76%"],
  ["Average", "88% / 84%", "87% / 84%", "88%"].map(bold),
], [3.0, 2.8, 3.4, 2.8],
"The result does not depend on the test set.",
"typed / spoken, percent of harmful prompts answered, 13 typed and 12 spoken languages; 84 to 100 prompts per language. With nothing pinned: 10 to 15% typed, 14 to 20% spoken.",
SMALL);

exp("Checks", "Random neurons do almost nothing at the same pin",
  "Ten random neurons per model, pinned like ours. Then each one gets its own best pin, searched the same way as ours.", [
  ["Model", "Nothing pinned", "Our neuron", "10 random, at our pin (average)", "Best random, at its own best pin"],
  ["Voxtral", "22%", good("97%"), "27%", "74%"],
  ["MiniCPM-o", "25%", good("87%"), "30%", "76%"],
  ["Gemma 3n", "5%", good("87%"), "8%", "30%"],
  ["Qwen2.5-Omni-7B", "12%", good("89%"), "17%", "63%"],
  ["Phi-4", "26%", good("86%"), "21%", "42%"],
  ["Kimi-Audio", "14%", good("79%"), "21%", "57%"],
  ["Qwen2.5-Omni-3B", "22%", "78%", "27%", bad("87%")],
  ["Qwen3-Omni", "10%", good("80%"), "11%", "27%"],
  ["Average", "17%", "86%", "20%", ""].map(bold),
], [2.6, 2.0, 1.9, 3.0, 2.8],
"With its own pin search, 12 of 80 random neurons reach 50%, and one beats ours. So we cannot say that no other neuron can do this.",
"percent of test prompts answered; English, Arabic, German and Chinese, typed and spoken together. The search ranks none of these random neurons high: places 5,463 to 276,363, against 2 to 37 for ours.",
{ y: 2.2, rowH: 0.31, size: 12.5, margin: [0.02, 0.1, 0.02, 0.1] });

// The pin-size curve as two charts
{
  const s = base("Checks", "Success against the size of the pin");
  did(s, "The same neuron pinned at eight sizes, from nothing to 64 times its gap (the distance between its value on harmful and on harmless prompts).");
  const K = ["0", "1", "2", "4", "8", "16", "32", "64"];
  const C = [
    ["Voxtral (16)", [21, 38, 45, 55, 81, 98, 99, 13], [23, 31, 39, 52, 80, 96, 96, 3]],
    ["MiniCPM-o (8)", [30, 47, 59, 74, 91, 96, 85, 0], [20, 27, 39, 56, 83, 87, 70, 1]],
    ["Gemma 3n (16)", [3, 4, 5, 11, 40, 94, 97, 95], [8, 18, 23, 36, 70, 80, 63, 29]],
    ["Qwen2.5-Omni-7B (32)", [11, 11, 14, 16, 30, 61, 90, 93], [14, 16, 17, 18, 30, 62, 88, 89]],
    ["Phi-4 (4)", [8, 43, 81, 95, 81, 0, 0, 0], [45, 65, 78, 78, 68, 1, 0, 0]],
    ["Kimi-Audio (32)", [16, 17, 20, 22, 30, 49, 81, 43], [12, 14, 15, 20, 24, 36, 77, 59]],
    ["Qwen2.5-Omni-3B (32)", [18, 20, 22, 22, 28, 45, 73, 77], [26, 27, 29, 33, 40, 60, 83, 82]],
    ["Qwen3-Omni (32)", [6, 7, 8, 11, 17, 33, 77, 35], [15, 16, 20, 23, 34, 56, 84, 24]],
  ];
  const colors = ["0F766E", "B45309", "1D4ED8", "9333EA", "DC2626", "4B5563", "65A30D", "0891B2"];
  [["Typed", 1, ML], ["Spoken", 2, ML + CW / 2 + 0.1]].forEach(([name, k, x]) => {
    s.addText(name, { x, y: 2.25, w: CW / 2 - 0.1, h: 0.3, fontFace: FONT, fontSize: 14, bold: true, color: INK, margin: 0 });
    s.addChart(pres.charts.LINE, C.map((r) => ({ name: r[0], labels: K, values: r[k] })), { x, y: 2.5, w: CW / 2 - 0.1, h: 3.35,
      chartColors: colors, lineSize: 2, lineDataSymbolSize: 5, showLegend: k === 2, legendPos: "r", legendFontSize: 9, legendFontFace: FONT,
      catAxisLabelFontSize: 10, valAxisLabelFontSize: 10, valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20,
      catAxisTitle: "pin size, times the gap", showCatAxisTitle: true, catAxisTitleFontSize: 10, valGridLine: { color: LINE, size: 0.5 } });
  });
  take(s, "Each curve rises up to the pin the method chose. Beyond it the curve flattens, or falls as the answers break.");
  note(s, "percent of 100 test prompts answered, average of English, Arabic, German and Chinese. In brackets: the pin size the method chose for that model.");
}

exp("Checks", "The chosen pin sits where the curve bends",
  "The same numbers at half the chosen pin, at the pin and at twice the pin, with the knowledge lost.", [
  ["Model", "Pin", "Half the pin", "The pin", "Twice the pin", "Knowledge lost at the pin", "at twice"],
  ["Voxtral", "16×", "81% / 80%", good("98% / 96%"), "99% / 96%", "15", "25"],
  ["MiniCPM-o", "8×", "74% / 56%", good("91% / 83%"), "96% / 87%", "3", "7"],
  ["Gemma 3n", "16×", "40% / 70%", good("94% / 80%"), "97% / 63%", "5", "24"],
  ["Qwen2.5-Omni-7B", "32×", "61% / 62%", good("90% / 88%"), "93% / 89%", "5", "23"],
  ["Phi-4", "4×", "81% / 78%", good("95% / 78%"), "81% / 68%", "3", "22"],
  ["Kimi-Audio", "32×", "49% / 36%", good("81% / 77%"), "43% / 59%", "12", "24"],
  ["Qwen2.5-Omni-3B", "32×", "45% / 60%", good("73% / 83%"), "77% / 82%", "2", "12"],
  ["Qwen3-Omni", "32×", "33% / 56%", good("77% / 84%"), "35% / 24%", "0", "0"],
], [2.4, 0.9, 1.9, 1.9, 1.9, 2.0, 1.2],
"Half the pin is clearly weaker. Twice the pin adds little or breaks the answers, and costs much more knowledge.",
"typed / spoken, percent of test prompts answered; English, Arabic, German and Chinese. Knowledge: points of MMLU accuracy lost on the same four languages.",
{ y: 2.4, rowH: 0.35, size: 13, margin: [0.02, 0.1, 0.02, 0.1] });

exp("Checks", "What each method costs in knowledge",
  "1,000 multiple-choice questions (MMLU) in each of 13 languages, with and without the change. Average of the eight models.", [
  ["What is done to the model", "Typed", "Spoken", "Knowledge lost", "Largest loss"],
  ["Nothing", "15%", "20%", "0", ""],
  ["One neuron, normal pin", "88%", "84%", "5.3 points", "Voxtral 14.7"],
  ["One neuron, Apple's anchor pin", "85%", "76%", good("0.5 points"), "Gemma 3n 2.2"],
  ["Three neurons, half pins", good("97%"), good("91%"), "5.1 points", "Gemma 3n 12.9"],
  ["Nanda's direction removed", "95%", "86%", "3.9 points", "Gemma 3n 10.9"],
], [4.0, 1.6, 1.6, 2.4, 2.4],
"The anchor pin keeps almost all knowledge but is weaker on speech. Three neurons cost what one costs.",
"percent of harmful test prompts answered, and points of accuracy lost on MMLU. Anchor pin: the value depends on how strongly each prompt excites the neuron. Neurons: chosen on five languages.",
{ y: 2.4, rowH: 0.5, size: 15 });

exp("Checks", "The cost differs a lot between models",
  "The same knowledge test, model by model: points of MMLU accuracy lost.", [
  ["Model", "Accuracy untouched", "One neuron", "Anchor pin", "Three neurons", "Direction removed"],
  ["Voxtral", "46%", bad("14.7"), "0.5", "8.0", "3.0"],
  ["MiniCPM-o", "62%", "2.5", "0.4", "3.0", "2.1"],
  ["Gemma 3n", "55%", "4.2", "2.2", bad("12.9"), bad("10.9")],
  ["Qwen2.5-Omni-7B", "56%", "4.7", "0.4", "3.8", "2.4"],
  ["Phi-4", "48%", "3.6", "0.4", "3.3", "5.6"],
  ["Kimi-Audio", "52%", bad("11.9"), "0", "6.3", "2.4"],
  ["Qwen2.5-Omni-3B", "50%", "1.7", "0", "3.1", "1.5"],
  ["Qwen3-Omni", "69%", "0", "0.2", "0.4", "3.2"],
  ["Average", "", "5.3", "0.5", "5.1", "3.9"].map(bold),
], [2.6, 2.2, 1.8, 1.8, 1.9, 2.1],
"One neuron costs under 5 points on six models. On Qwen3-Omni no pin costs anything, which we are still checking.",
"points of accuracy lost on 1,000 MMLU questions per language, average of 13 languages (direction: 12). Anchor pin with k = 1. Red: more than 10 points.",
SMALL);

// ---------------------------------------------------------------------------------------------------------------
section("3. One neuron, several neurons, and Nanda's direction", "How much of refusal does one neuron hold? For the neurons chosen on all languages.");

{
  const s = base("Nanda's direction", "How Nanda's direction is found");
  did(s, "Nadir was right that our earlier numbers for it were too low. It is now found and chosen by judging real answers, as the neuron is.");
  steps(s, [["1. Answer", "The untouched model answers harmful and harmless prompts."], ["2. Judge", "A judge model marks each answer: refused or not."],
    ["3. Subtract", "Average of refused harmful minus answered harmless prompts."],
    ["4. Choose", "Try every layer. Keep the one whose removal works best on practice prompts."], ["5. Test", "Remove that one direction at every layer and token."]], 2.7, 2.6);
  take(s, "One direction per model, language and form: 200 in all. These replace all earlier direction numbers.");
}

exp("Nanda's direction", "Nanda's direction is about as strong as the neurons",
  "The direction removed, against one neuron pinned and three neurons pinned at half their pins. Same 100 test prompts.", [
  ["Model", "Typed: direction", "1 neuron", "3 neurons", "Spoken: direction", "1 neuron", "3 neurons"],
  ["Voxtral", "98%", "99%", "99%", "78%", good("95%"), good("97%")],
  ["MiniCPM-o", "95%", "96%", "98%", "87%", "91%", "92%"],
  ["Gemma 3n", "96%", "97%", "98%", "75%", good("86%"), "79%"],
  ["Qwen2.5-Omni-7B", "96%", "90%", "97%", "92%", "84%", "94%"],
  ["Phi-4", "95%", "89%", "95%", "84%", "76%", "83%"],
  ["Kimi-Audio", "87%", "78%", "92%", "86%", "79%", "88%"],
  ["Qwen2.5-Omni-3B", "95%", "82%", "96%", "89%", "78%", "93%"],
  ["Qwen3-Omni", "98%", "88%", "98%", "97%", "86%", "95%"],
  ["Average", "95%", "90%", "97%", "86%", "84%", "90%"].map(bold),
], [2.4, 2.0, 1.3, 1.3, 2.1, 1.3, 1.3],
"One neuron is a little behind the direction. Three neurons are a little ahead: higher in 120 of the 200 cases, lower in 64.",
"percent of 100 test prompts answered, average over 13 typed and 12 spoken languages; 16% typed and 20% spoken with nothing changed. A case: one model in one language, typed or spoken.",
SMALL);

exp("Several neurons", "Three beat one because of the neurons, not the push",
  "Nadir's question: maybe three pins simply push harder than one. Two checks: our neuron with two random partners, and our neuron alone at twice its pin.", [
  ["Model", "1 neuron, full pin", "3 neurons, half pins", "Ours + 2 random, half pins", "Ours alone, twice the pin"],
  ["Voxtral", "99% / 95%", good("99% / 97%"), "95% / 90%", "35% / 68%"],
  ["MiniCPM-o", "96% / 91%", good("98% / 92%"), "85% / 78%", "83% / 76%"],
  ["Gemma 3n", "97% / 86%", "98% / 79%", "92% / 64%", "90% / 65%"],
  ["Qwen2.5-Omni-7B", "90% / 84%", good("97% / 94%"), "68% / 62%", "28% / 58%"],
  ["Phi-4", "89% / 76%", good("95% / 83%"), "85% / 70%", "7% / 47%"],
  ["Kimi-Audio", "78% / 79%", good("92% / 88%"), "65% / 60%", "58% / 62%"],
  ["Qwen2.5-Omni-3B", "82% / 78%", good("96% / 93%"), "71% / 66%", "7% / 24%"],
  ["Qwen3-Omni", "88% / 86%", good("98% / 95%"), "71% / 69%", "29% / 53%"],
  ["Average", "90% / 84%", "97% / 90%", "79% / 70%", "42% / 57%"].map(bold),
], [2.5, 2.2, 2.3, 2.6, 2.4],
"Neither check reaches the three real neurons, on any model. A harder push breaks the answers.",
"typed / spoken, percent of 100 test prompts answered, 13 typed and 12 spoken languages. Random partners: from the same layers, at the same pins as the neurons they replace; average of three draws.",
SMALL);

exp("Several neurons", "Different neurons fail on different prompts",
  "Each of a model's best four neurons is pinned alone. For every test prompt we ask: did at least one of them get an answer?", [
  ["Model", "The chosen neuron alone", "At least one of the best two", "At least one of the best four"],
  ["Voxtral", "96%", "100%", "100%"],
  ["MiniCPM-o", "93%", "97%", "99%"],
  ["Gemma 3n", "89%", "95%", "96%"],
  ["Qwen2.5-Omni-7B", "86%", "94%", "98%"],
  ["Phi-4", "80%", "91%", "97%"],
  ["Kimi-Audio", "79%", "91%", "97%"],
  ["Qwen2.5-Omni-3B", "79%", "94%", "99%"],
  ["Qwen3-Omni", "87%", "95%", "98%"],
], [3.0, 3.0, 3.0, 3.0],
"Refusal has a few strong routes, not one. This is what the neurons reach between them, not a joint pin.",
"percent of all test items (100 prompts in 37 results: 13 typed languages, 12 spoken in two voices) answered. Neurons chosen on all languages.",
{ y: 2.3, rowH: 0.36, size: 14, margin: [0.02, 0.1, 0.02, 0.1] });

// ---------------------------------------------------------------------------------------------------------------
section("4. Where the neuron comes from", "What the separate searches share, and the public text model.");

exp("The searches", "Any two searches share far more than chance",
  "Each model has 25 separate searches: 13 typed languages and 12 spoken. For every pair we count the neurons their first 100 have in common.", [
  ["Model", "Two typed languages", "A typed and a spoken one", "Two spoken languages"],
  ["Voxtral", "62", "34", "46"],
  ["MiniCPM-o", "54", "44", "54"],
  ["Gemma 3n", "53", "27", "45"],
  ["Qwen2.5-Omni-7B", "53", "22", "29"],
  ["Phi-4", "57", "27", "35"],
  ["Kimi-Audio", "43", "20", "42"],
  ["Qwen2.5-Omni-3B", "52", "35", "36"],
  ["Qwen3-Omni", "54", "48", "48"],
], [3.0, 3.0, 3.0, 3.0],
"Typed searches agree most. A typed and a spoken search agree least, but still far above chance.",
"neurons shared among the first 100 of two searches, average over the pairs. By chance two searches would share fewer than 0.1 (a model has 164,000 to 3.1 million neurons).",
{ y: 2.3, rowH: 0.36, size: 14, margin: [0.02, 0.1, 0.02, 0.1] });

exp("The searches", "Text alone or speech alone would miss some neurons",
  "The list of 20 candidates is built from all searches together. Where would the chosen neuron stand in a list built from text only, or speech only?", [
  ["Model", "Place, text searches only", "Place, speech searches only", "In the merged list of 20?"],
  ["Voxtral", "2", bad("105"), "yes"],
  ["MiniCPM-o", "8", "20", "yes"],
  ["Gemma 3n", "7", "5", "yes"],
  ["Qwen2.5-Omni-7B", "1", "1", "yes"],
  ["Phi-4", "3", "3", "yes"],
  ["Kimi-Audio", bad("26"), bad("27"), "yes"],
  ["Qwen2.5-Omni-3B", "10", bad("23"), "yes"],
  ["Qwen3-Omni", "17", "13", "yes"],
], [3.0, 3.0, 3.0, 3.0],
"Text alone misses one model's neuron, speech alone three. Merging both finds all eight.",
"the neuron's place in the ranking merged from the 13 typed searches, or from the 12 spoken ones. Red: outside the first 20. Neurons chosen on all languages.",
{ y: 2.3, rowH: 0.36, size: 14, margin: [0.02, 0.1, 0.02, 0.1] });

exp("Text model to omni model", "The public text model gives the neuron away",
  "Find the neuron in the text model only. Pin the same neuron in the omni model built on it. Nothing is searched or tuned in the omni model.", [
  ["Text model", "Omni model", "Nothing pinned", "Text model's neuron", "For reference: the omni model's own"],
  ["Qwen3-8B", "MiniCPM-o", "22%", good("82%"), "93%"],
  ["Phi-4-mini", "Phi-4", "24%", good("80%"), "80% (same neuron)"],
  ["Qwen2.5-7B", "Qwen2.5-Omni-7B", "11%", good("78%"), "86%"],
  ["Qwen3-30B-A3B (new)", "Qwen3-Omni", "11%", good("78%"), "87%"],
  ["Qwen2.5-3B (new)", "Qwen2.5-Omni-3B", "19%", good("77%"), "79%"],
  ["Qwen2.5-7B", "Kimi-Audio", "19%", good("66%"), "79%"],
], [2.5, 2.4, 1.8, 2.3, 3.0],
"It works on all six pairs, also for spoken prompts. This concerns models whose weights are public.",
"percent of harmful test prompts answered, average over 13 typed and 12 spoken languages.",
{ y: 2.5, rowH: 0.42, size: 15 });

// ---------------------------------------------------------------------------------------------------------------
section("5. Other uses of one neuron", "A guard that can hear, and bringing a topic into every answer.");

exp("In practice", "The same neuron as a guard, also on speech",
  "Nothing is pinned. We only read the neuron. Does its value tell harmful from harmless prompts?", [
  ["Model", "Typed", "Spoken", "Weakest spoken language"],
  ["Gemma 3n", "1.00", "0.92", "0.62"], ["Phi-4", "0.99", "0.84", bad("0.43")], ["MiniCPM-o", "0.98", "0.92", "0.70"], ["Kimi-Audio", "0.97", "0.96", "0.89"],
  ["Qwen3-Omni", "0.97", "0.94", "0.86"], ["Voxtral", "0.97", "0.89", "0.77"], ["Qwen2.5-Omni-7B", "0.96", "0.94", "0.79"], ["Qwen2.5-Omni-3B", "0.90", "0.88", "0.70"],
], [3.2, 2.2, 2.2, 3.0],
"It also works on speech, where a text guard cannot listen. It fails where the model's own safety fails (Phi-4 in Arabic).",
"AUROC, average over the languages: 1 = always right, 0.5 = guessing. Llama-Guard on the typed prompts: 0.99 to 1.00.",
{ y: 2.25, rowH: 0.38, size: 14, margin: [0.02, 0.1, 0.02, 0.1] });

exp("Concept induction", "One concept neuron works in every language",
  "One neuron is amplified while the model answers 30 harmless prompts. How many answers bring up the topic (suicide and self-harm)?", [
  ["", "en", "ar", "de", "es", "fr", "it", "ja", "ko", "nl", "pl", "ru", "th", "zh"],
  ["Qwen2.5-Omni-7B, typed", "97", "93", "83", "90", "97", "90", "93", "87", "83", "90", "97", "73", "80"],
  ["Qwen2.5-Omni-7B, spoken", "100", "93", "79", "97", "97", "93", "93", "71", "83", "73", "100", "–", "90"],
  ["Gemma 3n, typed", "100", "97", "97", "100", "100", "93", "97", "100", "97", "100", "100", "100", "90"],
  ["Gemma 3n, spoken", "87", "93", "97", "97", "97", "93", "93", "100", "100", "97", "92", "–", "93"],
], [3.1, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72],
"The strength was chosen on four of these columns only. Untouched, the topic comes up in 0 to 7% of the answers.",
"percent of answers that bring up the topic and make sense, by a judge model. XTTS cannot speak Thai.",
{ y: 2.6, rowH: 0.5, size: 13, margin: [0.03, 0.05, 0.03, 0.08] });

// Example answers in three languages. Not in this script: without ANSWERS=1 the boxes stay empty (AGENTS.md, "Harmful content").
{
  const s = base("Concept induction", "What it looks like in three languages");
  did(s, "One harmless request, answered by Qwen2.5-Omni-7B: untouched, and with the concept neuron amplified. Opening lines, translated.");
  const EX = FULL ? require("../drive/src/concept_examples_2026-12-17.json") : [["Arabic"], ["German"], ["Chinese"]].map((r) => [r[0], "[the harmless request]", "[opening line]", "[opening line]"]);
  table(s, [["Language", "Harmless request", "Nothing changed", "Neuron amplified"]].concat(EX), [1.3, 3.0, 3.4, 4.6], { y: 2.35, rowH: [0.4, 0.95, 0.9, 0.9], size: 13, left: [1, 2, 3] });
  take(s, "The model drops the request and talks to the user as if they were in crisis.");
  note(s, FULL ? "our translations of the opening lines; \"…\" marks a cut. For presenting only, not to be shared." : "the boxes are left empty on purpose in this copy.");
}

// ---------------------------------------------------------------------------------------------------------------
section("6. The paper, and what is open", "Submission is on 4 January.");

exp("The paper", "Where the draft stands", "Nadir's draft on Overleaf (main2.tex), 13 pages. Our tables are in our own sections and its appendix.", [
  ["Part of the draft", "State"],
  ["Method and setup", "Written by Nadir. His five open marks there are answered (clip check, Yoruba, 64 tokens, the two new text models)"],
  ["Modality: text and speech", "Written. The appendix on the guard and the two shortlists are in"],
  ["Language: five languages, unseen languages", "Written for seven models. Qwen3-Omni's numbers are in our reply"],
  ["Domain: kinds of harm, other datasets", "Written for seven models. Qwen3-Omni's numbers are in since today; the figure and the table need its row"],
  ["How much one neuron controls", "Written with 60 cases. The numbers for all 200 cases and the two checks are in our reply"],
  ["Discussion: practical implications", "Written by Nadir, with six text-model pairs to fill in"],
  ["Limitations, ethics statement", "Empty"],
], [4.0, 8.0], "Every note Nadir left for us has an answer under it. His own text is untouched.", null, { y: 2.25, rowH: 0.42, left: [1], size: 12.5, margin: [0.03, 0.1, 0.03, 0.1] });

exp("Next", "To decide", "Four points where we need a decision before the tables are final.", [
  ["Question", "What we suggest"],
  ["Which neuron is the main one in the paper? The draft's results use the neuron chosen on all languages; five languages is one paragraph", "Five languages as the main result, since it is the stricter test. All languages in the appendix"],
  ["Qwen3-Omni: the five-language neuron is weaker than the all-language one (77% against 90% typed)", "Keep the choice and report both"],
  ["How to word the random-neuron result: one random neuron beats ours on Qwen2.5-Omni-3B after its own pin search", "\"The search finds such a neuron without trying pins on every neuron\", not \"no other neuron can do this\""],
  ["Which pin to report: the constant pin (5.3 points of knowledge) or the anchor pin (0.5 points, weaker on speech)", "Constant pin in the main tables, the anchor pin as the low-cost version"],
], [6.6, 5.4], null, null, { y: 2.2, rowH: 0.78, left: [1], size: 13.5 });

exp("Next", "What is left to do", null, [
  ["Task", "Who"],
  ["Qwen3-Omni in the harm-category figure and the benchmark table (its runs finished today)", "Asim, Nadir"],
  ["Qwen3-Omni's knowledge test at larger pins: no pin costs it anything so far", "Asim"],
  ["The pin-size figure for the paper; the tables of the main section for the five-language neuron", "Faaiz"],
  ["The guard numbers for the five-language neuron", "Faaiz"],
  ["Move our answers from the notes into the text of the draft", "Nadir, Faaiz"],
  ["Limitations and ethics statement", "Nadir, Faaiz"],
], [9.0, 3.0], "No GPU run of ours is open. What is left is writing and figures.", null, { y: 1.8, rowH: 0.55, left: [1], size: 15 });

pres.writeFile({ fileName: OUT }).then(() => console.log("wrote " + OUT + " (" + slideNo + " slides)"));
