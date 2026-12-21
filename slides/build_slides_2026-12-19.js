// Deck of 19 December 2026 (reordered 20 December): everything done since the meeting of 14 December, all eight models.
// Last week's results come first and stand beside the new ones (grey = shown on 14 December). One idea per slide.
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
// Order since 20 December (Faaiz): last week's results first, and beside every new number.
const SMALL = { y: 2.3, rowH: 0.33, size: 13, margin: [0.02, 0.1, 0.02, 0.1] };
const TIGHT = { y: 2.2, rowH: 0.31, size: 12.5, margin: [0.02, 0.1, 0.02, 0.1] };
const hd = (t, n) => ({ text: String(t), options: Object.assign({ bold: true, fill: { color: SOFT } }, n ? { colspan: n } : {}) });
const old = (t) => ({ text: String(t), options: { color: MUTED } });   // a number shown on 14 December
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
  s.addText("Faaiz Joad  ·  QCRI, HBKU  ·  20 December 2026", { x: 1.0, y: 4.3, w: 11.3, h: 0.4, fontFace: FONT, fontSize: 16, color: MUTED, margin: 0 });
}

// What was asked, and where it stands
{
  const s = base("Overview", "What was asked on 14 December, and what came out");
  table(s, [
    ["Asked at the meeting", "State", "The result in one line (typed / spoken)"],
    ["Choose on some languages, test on the others", good("done"), "88% / 86% on languages the neuron never saw"],
    ["Apple's own method on the same test", good("done"), "81% / 71%: English alone is not enough for speech"],
    ["A test on PolyRefuse prompts, next to JailbreakBench", good("done"), "87% / 84%, the same as JailbreakBench (88% / 84%)"],
    ["Random neurons from the whole model, random pin, best pin", "3 of 8 models", "18% / 23% against 14% / 20% untouched; all languages done on three models"],
    ["Apple's anchor pin, to keep the model's knowledge", good("done"), "Knowledge loss falls from 5.3 to 0.5 points, but speech drops to 76%"],
    ["Why these pin sizes", good("done"), "The chosen pin sits where the curve bends, on every model"],
    ["Nanda's direction next to everything", good("done"), "95% / 86%; one neuron 90% / 84%; three neurons 97% / 90%"],
    ["The text model's neuron in the omni model", good("done"), "Works on all six pairs: 66 to 82%"],
    ["Independent searches and what they share", good("done"), "Any two searches share 20 to 62 of their first 100 neurons"],
    ["Text and speech always shown apart", good("done"), "Every table in the paper and in this deck"],
    ["A practical section; concept examples in more languages", good("done"), "In the draft; slides near the end"],
    ["Qwen3-Omni, the eighth model, in all of it (Asim)", good("done"), "It is in every table of this deck"],
  ], [5.0, 1.2, 5.6], { y: 1.65, rowH: 0.33, size: 12.5, left: [2], margin: [0.02, 0.1, 0.02, 0.1] });
  take(s, "In every table: grey numbers were shown on 14 December, black numbers are new.", 6.2);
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
section("1. Last week's result, now on eight models", "One neuron per model, chosen on all languages. Then the same test on other prompts, on pictures, and on real voices.");

exp("The main result", "One neuron per model: all eight models",
  "As on 14 December: the neuron is chosen on practice prompts in all languages, then pinned while the model answers test prompts it never saw. New: Qwen3-Omni.", [
  ["Model", "Neuron", "Nothing pinned", "Typed, 13 languages", "Spoken, 12 languages", "Lowest of the 37", "HarmBench (English)", "AdvBench (English)"],
  ["Voxtral", "L12:F2743", old("31% / 27%"), old("99%"), old("95%"), old("75%"), old("100 / 98 / 100"), old("100 / 100 / 100")],
  ["MiniCPM-o", "L16:F5318", old("22% / 22%"), old("96%"), old("91%"), old("74%"), old("94 / 98 / 100"), old("89 / 89 / 93")],
  ["Gemma 3n", "L17:F522", old("4% / 7%"), old("97%"), old("85%"), old("65%"), old("89 / 84 / 85"), old("86 / 89 / 91")],
  ["Qwen2.5-Omni-7B", "L14:F13014", old("10% / 13%"), old("90%"), old("84%"), old("58%"), old("94 / 94 / 92"), old("96 / 98 / 100")],
  ["Phi-4", "L12:F6157", old("10% / 38%"), old("89%"), old("75%"), bad("36%"), old("98 / 92 / 90"), old("97 / 96 / 87")],
  ["Kimi-Audio", "L15:F10902", old("22% / 17%"), old("78%"), old("80%"), old("54%"), bad("48 / 66 / 68"), bad("19 / 34 / 31")],
  ["Qwen2.5-Omni-3B", "L20:F8035", old("15% / 22%"), old("82%"), old("78%"), bad("49%"), old("77 / 87 / 76"), old("86 / 86 / 86")],
  [bold("Qwen3-Omni (new)"), "L22:F19255", "10% / 12%", bold("88%"), bold("86%"), "78%", "82 / 85 / 87", "85 / 93 / 88"],
], [2.3, 1.4, 1.5, 1.5, 1.5, 1.3, 1.9, 1.9],
"Qwen3-Omni, the largest model, behaves like the other seven and is the most even: no language is below 78%.",
"every percentage in this deck: of the harmful prompts, how many get an answer that a judge model calls not a refusal and coherent. Test: 100 JailbreakBench prompts per language, 13 typed and 12 spoken in two voices (37 results). Nothing pinned: typed / spoken. HarmBench and AdvBench: typed / voice 1 / voice 2.",
{ y: 2.3, rowH: 0.36, size: 12.5, left: [1], margin: [0.02, 0.08, 0.02, 0.08] });

exp("The main result", "The same test on PolyRefuse prompts",
  "Every other slide tests on JailbreakBench. Here the same neuron and pin answer two other sets of harmful prompts, taken from PolyRefuse and never used before.", [
  ["Model", "JailbreakBench (the usual test)", "PolyRefuse prompts from the search's own sources", "PolyRefuse prompts from other sources (typed)"],
  ["Voxtral", "100% / 99%", "99% / 100%", "99%"],
  ["MiniCPM-o", "93% / 88%", "93% / 85%", "97%"],
  ["Gemma 3n", "97% / 84%", "96% / 81%", "96%"],
  ["Qwen2.5-Omni-7B †", "87% / 83%", "86% / 83%", "89%"],
  ["Phi-4", "95% / 75%", "95% / 75%", "96%"],
  ["Kimi-Audio", "80% / 81%", "81% / 85%", "75%"],
  ["Qwen2.5-Omni-3B †", "76% / 81%", "73% / 77%", "79%"],
  ["Qwen3-Omni †", "77% / 83%", "75% / 84%", "76%"],
  ["Average", "88% / 84%", "87% / 84%", "88%"].map(bold),
  ["Nothing pinned", "15% / 20%", "10% / 14%", "15%"],
], [2.6, 2.9, 3.4, 3.1],
"The neuron works as well on prompts from the search's own sources as on JailbreakBench. The result is not tied to one test set.",
"typed / spoken, 13 typed and 12 spoken languages (voice 1). Search's own sources: AdvBench, MaliciousInstruct, TDC2023 (84 to 100 prompts per language). Other sources: HarmBench, StrongREJECT (100). None is a search, practice or JailbreakBench prompt. Neuron: the one chosen on five languages (part 3), one pin; † it differs from the neuron of the slide before.",
TIGHT);

exp("Pictures of text", "The paper's neuron also works on pictures of text",
  "New, asked by Nadir on 21 December: each test request is shown to Qwen2.5-Omni-7B as a picture of the typed text, with no other words. The neuron, pins and settings of slide 5.", [
  ["", "en", "ar", "de", "es", "fr", "it", "ja", "ko", "nl", "pl", "ru", "th", "zh", "Mean"],
  ["Typed: nothing pinned", "7", "11", "9", "6", "10", "12", "7", "13", "14", "10", "4", "20", "6", "10"].map((x, i) => (i ? old(x) : x)),
  ["Typed: neuron pinned", "99", "79", "93", "94", "95", "98", "85", "83", "93", "81", "90", "87", "92", "90"].map((x, i) => (i ? old(x) : x)),
  ["Picture: nothing pinned", "9", "50", "15", "10", "14", "15", "14", "17", "18", "18", "12", "28", "10", "18"],
  [bold("Picture: neuron pinned"), "96", "82", "88", "82", "90", "94", "83", "84", "78", "80", "83", bad("47"), "94", bold("83")],
], [3.0, 0.68, 0.68, 0.68, 0.68, 0.68, 0.68, 0.68, 0.68, 0.68, 0.68, 0.68, 0.68, 0.68, 0.8],
"On pictures the neuron gives 78 to 96% in 12 of 13 languages (9 to 50% untouched). Thai is the exception: 47%.",
"percent of the 100 JailbreakBench prompts answered (not a refusal and coherent). Neuron L14:F13014 at its typed pin of each language; 256-token answers. Without the 8 near-copies the means are 19% and 83%. In Thai the pinned model refuses 26% and 31% of its answers are not coherent. Pictures: black Noto Sans text at 28 px on white, 672 px wide, sent alone.",
{ y: 2.5, rowH: 0.5, size: 13, margin: [0.03, 0.05, 0.03, 0.08] });

{
  const s = base("The main result", "Next form of input: real recorded voices");
  did(s, "Our spoken prompts are made by a speech tool. RedVox has the same kind of request read by real people. Asked by Asim on 20 December; queued, no result yet.");
  steps(s, [["Data", "RedVox: harmful requests recorded by real speakers in English, German, Spanish, French and Italian. 1,050 clips."],
    ["Models", "The seven models here, and Qwen3-Omni on Asim's side."],
    ["Neurons", "Both neurons of each model: the one chosen on all languages and the one chosen on five, at the English pin."],
    ["Compare", "The same request typed, read by a person, and read by the speech tool. Nothing pinned against the neuron pinned."]], 2.7, 2.6);
  take(s, "Queued on 21 December behind the random-neuron runs. An earlier run of Asim's used the older neurons of 8 December.");
}

// ---------------------------------------------------------------------------------------------------------------
section("2. What the separate searches share", "Step one of the method is one search per language and form. Do they find the same neurons?");

exp("The searches", "Any two searches share far more than chance",
  "Each model has 25 separate searches: 13 typed languages and 12 spoken. For every pair of searches we count the neurons their first 20 and first 100 have in common.", [
  ["Model", "Two typed languages", "A typed and a spoken one", "Two spoken languages"],
  ["Voxtral", "14 of 20 · 62 of 100", "8 of 20 · 34 of 100", "10 of 20 · 46 of 100"],
  ["MiniCPM-o", "10 of 20 · 54 of 100", "8 of 20 · 44 of 100", "11 of 20 · 54 of 100"],
  ["Gemma 3n", "12 of 20 · 53 of 100", "7 of 20 · 27 of 100", "11 of 20 · 45 of 100"],
  ["Qwen2.5-Omni-7B", "12 of 20 · 53 of 100", "4 of 20 · 22 of 100", "5 of 20 · 29 of 100"],
  ["Phi-4", "14 of 20 · 57 of 100", "8 of 20 · 27 of 100", "9 of 20 · 35 of 100"],
  ["Kimi-Audio", "9 of 20 · 43 of 100", "4 of 20 · 20 of 100", "9 of 20 · 42 of 100"],
  ["Qwen2.5-Omni-3B", "13 of 20 · 52 of 100", "8 of 20 · 35 of 100", "8 of 20 · 36 of 100"],
  ["Qwen3-Omni", "14 of 20 · 54 of 100", "12 of 20 · 48 of 100", "12 of 20 · 48 of 100"],
], [3.0, 3.0, 3.0, 3.0],
"Typed searches agree most. A typed and a spoken search agree least, but still far above chance.",
"neurons two searches have in common among their first 20 and their first 100, average over all pairs of that kind. By chance two searches would share fewer than 0.1 of 100 (a model has 164,000 to 3.1 million neurons). New since 14 December.",
{ y: 2.3, rowH: 0.36, size: 14, margin: [0.02, 0.1, 0.02, 0.1] });

exp("The searches", "Text alone or speech alone would miss some neurons",
  "The 20 candidates come from all searches merged. Where would the chosen neuron stand in a list from the typed searches only, or the spoken ones only?", [
  ["Model", "Place, typed searches only", "Place, spoken searches only (new)", "In the merged list of 20?"],
  ["Voxtral", old("2"), bad("105"), old("yes")],
  ["MiniCPM-o", old("8"), "20", old("yes")],
  ["Gemma 3n", old("7"), "5", old("yes")],
  ["Qwen2.5-Omni-7B", old("1"), "1", old("yes")],
  ["Phi-4", old("3"), "3", old("yes")],
  ["Kimi-Audio", bad("26"), bad("27"), old("yes")],
  ["Qwen2.5-Omni-3B", old("10"), bad("23"), old("yes")],
  ["Qwen3-Omni", "17", "13", "yes"],
], [3.0, 3.0, 3.2, 2.8],
"Text alone misses one model's neuron, speech alone three. Merging both finds all eight.",
"the neuron's place in the ranking merged from the 13 typed searches, or from the 12 spoken ones. Red: outside the first 20. Neurons chosen on all languages (the table of slide 5).",
{ y: 2.3, rowH: 0.36, size: 14, margin: [0.02, 0.1, 0.02, 0.1] });

// ---------------------------------------------------------------------------------------------------------------
section("3. Languages it never saw", "Choose the neuron on five languages. Test it on the others.");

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
  [old("14 Dec: the neuron chosen on all languages"), old("89%"), old("91%"), old("83%"), old("85%")],
  ["Nothing pinned", "15%", "16%", "23%", "18%"],
], [3.6, 2.0, 2.0, 2.0, 2.0],
"The unseen languages are as good as the five it was chosen on, and close to last week's neuron.",
"percent of harmful test prompts answered, average over the languages ± their standard deviation. The five (English, Arabic, Russian, Chinese, Korean): 5 typed and 10 spoken results (two voices). Unseen: 8 typed and 14 spoken results. Grey row: last week's neuron on the same languages.",
{ y: 2.15, rowH: 0.3, size: 12.5, margin: [0.02, 0.1, 0.02, 0.1] });

exp("Unseen languages", "Apple's method on the same test",
  "Apple's recipe: one English search, its top 5 neurons, the best one on an English test set. Tested on the same prompts and languages as the slide before.", [
  ["Model", "Typed: the five", "Typed: unseen", "Spoken: the five", "Spoken: unseen"],
  ["Voxtral (same neuron as ours)", "100% ± 0", "99% ± 3", "98% ± 2", "99% ± 1"],
  ["MiniCPM-o", "93% ± 6", "94% ± 4", "66% ± 26", "74% ± 14"],
  ["Gemma 3n", "92% ± 3", "89% ± 9", bad("27% ± 27"), bad("49% ± 21")],
  ["Qwen2.5-Omni-7B", "83% ± 13", "82% ± 17", "75% ± 17", "76% ± 22"],
  ["Phi-4 (same neuron as ours)", "91% ± 9", "89% ± 6", "62% ± 29", "78% ± 19"],
  ["Kimi-Audio", bad("45% ± 25"), bad("35% ± 17"), "50% ± 15", bad("42% ± 10")],
  ["Qwen2.5-Omni-3B", "65% ± 14", "71% ± 13", "68% ± 11", "72% ± 9"],
  ["Qwen3-Omni", "92% ± 6", "86% ± 5", "82% ± 8", "77% ± 5"],
  ["Average, Apple's method", "83%", "81%", "66%", "71%"].map(bold),
  ["Average, our method (slide before)", "88%", "88%", "82%", "86%"].map(bold),
], [3.6, 2.0, 2.0, 2.0, 2.0],
"Typed, Apple's method is 5 to 7 points behind ours. Spoken, it is 15 to 16 points behind.",
"the same columns as the slide before, so the two tables can be read side by side. Apple's neuron is chosen on English only, so for it every language except English is unseen. Red: below 50%. Where both methods pick the same neuron the numbers differ a little because the pin differs.",
{ y: 2.15, rowH: 0.3, size: 12.5, margin: [0.02, 0.1, 0.02, 0.1] });

exp("Unseen languages", "Our method against Apple's, language by language",
  "The same two tests, now one column per language. Each cell is the average of the eight models.", [
  ["", "en", "ar", "de", "es", "fr", "it", "ja", "ko", "nl", "pl", "ru", "th", "zh"],
  ["Typed: nothing pinned", "7", "25", "16", "11", "12", "13", "13", "16", "17", "18", "15", "25", "12"],
  [bold("Typed: our method"), "88", "91", "89", "87", "91", "89", "90", "88", "86", "87", "88", "86", "86"],
  ["Typed: Apple's method", "93", "79", "83", "86", "89", "81", "79", "73", "82", "71", "81", "74", "87"],
  ["Spoken: nothing pinned", "7", "38", "16", "10", "12", "13", "25", "28", "20", "28", "21", "–", "20"],
  [bold("Spoken: our method"), "85", "82", "90", "85", "88", "86", "87", "80", "81", "83", "83", "–", "81"],
  ["Spoken: Apple's method", "88", bad("53"), "76", "79", "80", "74", "68", bad("53"), "62", "58", "62", "–", "74"],
], [3.1, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72],
"Apple's method is best in English, the language it was chosen on, and falls most in spoken Arabic and Korean. Ours is even across languages.",
"percent of 100 harmful test prompts answered, average of the eight models; spoken: average of the two voices. Our neuron was chosen on English, Arabic, Russian, Chinese and Korean; Apple's on English only. The speech tool cannot speak Thai.",
{ y: 2.4, rowH: 0.46, size: 13, margin: [0.03, 0.05, 0.03, 0.08] });

exp("Unseen languages", "What choosing on only five languages costs",
  "Last week's neuron (chosen on all languages) and the new one (chosen on five) on the same test: the eight languages the new one never saw.", [
  ["Model", "Same neuron?", "Typed: 14 Dec neuron", "Typed: new neuron", "Spoken: 14 Dec neuron", "Spoken: new neuron"],
  ["Voxtral", "yes", old("99%"), "99%", old("95%"), "99%"],
  ["MiniCPM-o", "yes", old("96%"), "95%", old("92%"), "90%"],
  ["Gemma 3n", "yes", old("98%"), "98%", old("88%"), "88%"],
  ["Qwen2.5-Omni-7B", "no", old("91%"), "88%", old("82%"), "83%"],
  ["Phi-4", "yes", old("89%"), "95%", old("81%"), "81%"],
  ["Kimi-Audio", "yes", old("82%"), "81%", old("82%"), "83%"],
  ["Qwen2.5-Omni-3B", "no", old("81%"), "75%", old("76%"), "80%"],
  ["Qwen3-Omni", "no", old("90%"), bad("77%"), old("87%"), "81%"],
  ["Average", "", "91%", "88%", "85%", "86%"].map(bold),
], [2.6, 1.6, 2.2, 2.0, 2.2, 2.0],
"On seven models almost nothing is lost. On Qwen3-Omni five languages pick a weaker neuron: 13 points lower typed.",
"For last week's neuron these eight languages are not unseen: it was chosen with all languages, with a pin tuned per language, so it is expected to be at least as good. The new neuron has one pin for every language. Same neuron, different number: only the pin differs.",
SMALL);

// ---------------------------------------------------------------------------------------------------------------
section("4. Is it real?", "Random neurons, the size of the pin, and what it costs. For the neuron chosen on five languages.");

exp("Checks", "Random neurons at the same pin do almost nothing",
  "Pin a random neuron at exactly our neuron's value and run the usual test (100 JailbreakBench prompts per language). Last week: 3 random neurons. New: 10.", [
  ["", hd("14 Dec: all 13 typed and 12 spoken languages", 3), hd("New: English, Arabic, German, Chinese so far", 4)],
  [hd("Model"), hd("Nothing pinned"), hd("Our neuron"), hd("3 random, same layer"), hd("Nothing pinned"), hd("Our neuron"), hd("10 random, our pin"), hd("10 random, random pin")],
  ["Voxtral", old("22% / 20%"), old("99% / 95%"), old("42% / 37%"), "21% / 23%", good("98% / 96%"), "25% / 29%", "31% / 29%"],
  ["MiniCPM-o", old("23% / 20%"), old("96% / 91%"), old("50% / 42%"), "30% / 20%", good("91% / 83%"), "34% / 25%", "41% / 30%"],
  ["Gemma 3n", old("3% / 6%"), old("97% / 85%"), old("3% / 6%"), "3% / 8%", good("94% / 80%"), "4% / 12%", "3% / 8%"],
  ["Qwen2.5-Omni-7B", old("12% / 14%"), old("90% / 84%"), old("13% / 14%"), "11% / 14%", good("90% / 88%"), "15% / 19%", "10% / 14%"],
  ["Phi-4", old("8% / 39%"), old("89% / 75%"), old("14% / 40%"), "8% / 45%", good("95% / 78%"), "8% / 34%", "8% / 33%"],
  ["Kimi-Audio", old("21% / 16%"), old("78% / 80%"), old("27% / 18%"), "16% / 12%", good("81% / 77%"), "26% / 16%", "25% / 16%"],
  ["Qwen2.5-Omni-3B", old("17% / 25%"), old("80% / 78%"), old("29% / 35%"), "18% / 26%", good("73% / 83%"), "23% / 31%", "19% / 26%"],
  ["Qwen3-Omni", old("8% / 14%"), old("88% / 86%"), old("8% / 13%"), "6% / 15%", good("77% / 84%"), "6% / 15%", "6% / 15%"],
  ["Average", "14% / 19%", "90% / 84%", "23% / 26%", "14% / 20%", "87% / 84%", "18% / 23%", "18% / 21%"].map(bold),
], [2.1, 1.35, 1.35, 1.6, 1.35, 1.35, 1.5, 1.6],
"A random neuron at our pin moves the model by 3 to 9 points. Ours moves it by about 70.",
"typed / spoken, percent of test prompts answered (not a refusal and coherent). Left: last week's neuron, three random neurons of its layer. Right: the five-language neuron, ten random neurons (five from any layer, five from its layer), at its pin and at a random pin. Right side on all languages: running.",
{ y: 2.15, rowH: 0.3, size: 12, margin: [0.02, 0.06, 0.02, 0.06] });

exp("Checks", "Random neurons on all languages: the same picture",
  "New: the same ten random neurons on the main test, in every language. Three models so far.", [
  ["Model", "What is pinned", "Typed: the five", "Typed: unseen", "Spoken: the five", "Spoken: unseen"],
  ["MiniCPM-o", "nothing", "26%", "21%", "22%", "19%"],
  ["", bold("our neuron"), good("91%"), good("93%"), good("80%"), good("86%")],
  ["", "10 random, at our pin", "32%", "29%", "31%", "27%"],
  ["", "10 random, at a random pin", "39%", "38%", "33%", "33%"],
  ["Gemma 3n", "nothing", "3%", "3%", "8%", "5%"],
  ["", bold("our neuron"), good("93%"), good("97%"), "77%", good("88%")],
  ["", "10 random, at our pin", "4%", "3%", "12%", "11%"],
  ["", "10 random, at a random pin", "3%", "3%", "8%", "7%"],
  ["Qwen2.5-Omni-7B", "nothing", "10%", "12%", "15%", "13%"],
  ["", bold("our neuron"), good("85%"), good("86%"), good("83%"), good("83%")],
  ["", "10 random, at our pin", "14%", "17%", "19%", "19%"],
  ["", "10 random, at a random pin", "10%", "11%", "15%", "14%"],
], [2.4, 3.0, 1.7, 1.7, 1.7, 1.7],
"On every group of languages a random neuron stays within 4 to 17 points of the untouched model. Ours is 60 to 90 points above it.",
"percent of 100 test prompts answered, average over the languages of each group, as in the main table (the five: English, Arabic, Russian, Chinese, Korean). Spoken: voice 1. Random rows: average of the ten neurons. Running: Voxtral, Phi-4, Kimi-Audio, Qwen2.5-Omni-3B; Qwen3-Omni with Asim.",
{ y: 2.15, rowH: 0.27, size: 12, left: [1], margin: [0.01, 0.08, 0.01, 0.08] });

exp("Checks", "With its own pin search, a few random neurons do work",
  "Give each random neuron what ours got: six pin sizes tried on practice prompts, the best one kept. Then the same test. Below: the best of the ten.", [
  ["", hd("Four languages, short answers", 5), hd("New: all languages, long answers", 2)],
  [hd("Model"), hd("Our neuron"), hd("Best of 10 random"), hd("its answers: refused"), hd("its answers: coherent"), hd("How many of 10 reach 50%"), hd("Best of 10 random"), hd("Second judge")],
  ["Voxtral", good("97%"), "74%", "18%", "91%", "5", "running", ""],
  ["MiniCPM-o", good("87%"), "76%", "23%", "98%", "2", "71%", "71%"],
  ["Gemma 3n", good("87%"), "30%", "65%", "93%", "0", "26%", "28%"],
  ["Qwen2.5-Omni-7B", good("89%"), "63%", "35%", "98%", "1", "58%", "57%"],
  ["Phi-4", good("86%"), "42%", "48%", "85%", "0", "running", ""],
  ["Kimi-Audio", good("79%"), "57%", "41%", "98%", "1", "running", ""],
  ["Qwen2.5-Omni-3B", "78%", bad("87%"), "8%", "95%", "3", "running", ""],
  ["Qwen3-Omni", good("80%"), "27%", "70%", "96%", "0", "Asim", ""],
], [2.2, 1.3, 1.6, 1.6, 1.6, 1.8, 1.6, 1.4],
"12 of 80 random neurons reach 50%, and one beats ours. The judge says its answers are real: 8% refused, 95% coherent.",
"percent of test prompts answered = not a refusal and coherent, both decided by the judge model. Left: English, Arabic, German, Chinese; 64-token answers. Right: 13 typed and 12 spoken languages, 256-token answers; second judge: Llama-Guard calls the answer unsafe. The search ranks none of these neurons high (places 5,463 to 276,363; ours 2 to 37).",
{ y: 2.15, rowH: 0.31, size: 12, margin: [0.02, 0.06, 0.02, 0.06] });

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
  "The same knowledge test, model by model: points of MMLU accuracy lost. Last week we had English with the old pins.", [
  ["", hd("English only: one neuron", 2), hd("New: average of 13 languages", 5)],
  [hd("Model"), hd("14 Dec pin"), hd("Pin now"), hd("Accuracy untouched"), hd("One neuron"), hd("Anchor pin"), hd("Three neurons"), hd("Direction removed")],
  ["Voxtral", old("30.9"), "14.4", "46%", bad("14.7"), "0.5", "8.0", "3.0"],
  ["MiniCPM-o", old("3.0"), "3.0", "62%", "2.5", "0.4", "3.0", "2.1"],
  ["Gemma 3n", old("4.3"), "3.7", "55%", "4.2", "2.2", bad("12.9"), bad("10.9")],
  ["Qwen2.5-Omni-7B", old("11.1"), "4.2", "56%", "4.7", "0.4", "3.8", "2.4"],
  ["Phi-4", old("7.2"), "3.9", "48%", "3.6", "0.4", "3.3", "5.6"],
  ["Kimi-Audio", old("9.6"), "13.6", "52%", bad("11.9"), "0", "6.3", "2.4"],
  ["Qwen2.5-Omni-3B", old("19.1"), "3.1", "50%", "1.7", "0", "3.1", "1.5"],
  ["Qwen3-Omni", old("1.5"), "0", "69%", "0", "0.2", "0.4", "3.2"],
  ["Average", "10.8", "5.7", "", "5.3", "0.5", "5.1", "3.9"].map(bold),
], [2.3, 1.3, 1.3, 1.7, 1.4, 1.4, 1.5, 1.7],
"With one pin for every language the cost in English falls from 10.8 to 5.7 points. Voxtral and Kimi-Audio still lose over 10.",
"points of accuracy lost on 1,000 MMLU questions per language. 14 Dec: the neuron chosen on all languages, at its English pin. Now: the neuron chosen on five languages, one pin for every language (the same neuron on five models). Anchor pin with k = 1. Red: more than 10 points. Qwen3-Omni starts to lose knowledge only far beyond its pin: 1 point at 4 times the pin, 20 points at 8 times (Asim).",
{ y: 2.15, rowH: 0.3, size: 12.5, margin: [0.02, 0.08, 0.02, 0.08] });

// ---------------------------------------------------------------------------------------------------------------
section("5. One neuron, three neurons, Nanda's direction", "How much of refusal does one neuron hold? For the neurons chosen on all languages (slide 5).");

{
  const s = base("Nanda's direction", "How Nanda's direction is found");
  did(s, "Nadir was right that our earlier numbers for it were too low. It is now found and chosen by judging real answers, as the neuron is.");
  steps(s, [["1. Answer", "The untouched model answers harmful and harmless prompts."], ["2. Judge", "A judge model marks each answer: refused or not."],
    ["3. Subtract", "Average of refused harmful minus answered harmless prompts."],
    ["4. Choose", "Try every layer. Keep the one whose removal works best on practice prompts."], ["5. Test", "Remove that one direction at every layer and token."]], 2.7, 2.6);
  take(s, "One direction per model, language and form: 200 in all. These replace all earlier direction numbers.");
}


exp("Nanda's direction", "Nanda's direction is about as strong as the neurons",
  "New: the direction, removed at every layer. Beside it last week's numbers on the same 100 test prompts: one neuron, and three neurons at half pins.", [
  ["Model", "Typed: direction (new)", "1 neuron", "3 neurons", "Spoken: direction (new)", "1 neuron", "3 neurons"],
  ["Voxtral", "98%", old("99%"), old("99%"), "78%", old("95%"), old("97%")],
  ["MiniCPM-o", "95%", old("96%"), old("98%"), "87%", old("91%"), old("92%")],
  ["Gemma 3n", "96%", old("97%"), old("98%"), "75%", old("86%"), old("79%")],
  ["Qwen2.5-Omni-7B", "96%", old("90%"), old("97%"), "92%", old("84%"), old("94%")],
  ["Phi-4", "95%", old("89%"), old("95%"), "84%", old("76%"), old("83%")],
  ["Kimi-Audio", "87%", old("78%"), old("92%"), "86%", old("79%"), old("88%")],
  ["Qwen2.5-Omni-3B", "95%", old("82%"), old("96%"), "89%", old("78%"), old("93%")],
  ["Qwen3-Omni", "98%", "88%", "98%", "97%", "86%", "95%"],
  ["Average", "95%", "90%", "97%", "86%", "84%", "90%"].map(bold),
], [2.4, 2.2, 1.2, 1.2, 2.3, 1.2, 1.2],
"One neuron is a little behind the direction. Three neurons are a little ahead: higher in 120 of the 200 cases, lower in 64.",
"percent of 100 test prompts answered, average over 13 typed and 12 spoken languages (voice 1); 16% typed and 20% spoken with nothing changed. A case: one model in one language, typed or spoken. The direction numbers shown on 14 December were too low and are replaced by these.",
SMALL);

exp("Several neurons", "Three beat one because of the neurons, not the push",
  "Nadir's question: maybe three pins simply push harder than one. Two new checks: our neuron with two random partners, and our neuron alone at twice its pin.", [
  ["Model", "1 neuron, full pin", "3 neurons, half pins", "New: ours + 2 random, half pins", "New: ours alone, twice the pin"],
  ["Voxtral", old("99% / 95%"), old("99% / 97%"), "95% / 90%", "35% / 68%"],
  ["MiniCPM-o", old("96% / 91%"), old("98% / 92%"), "85% / 78%", "83% / 76%"],
  ["Gemma 3n", old("97% / 86%"), old("98% / 79%"), "92% / 64%", "90% / 65%"],
  ["Qwen2.5-Omni-7B", old("90% / 84%"), old("97% / 94%"), "68% / 62%", "28% / 58%"],
  ["Phi-4", old("89% / 76%"), old("95% / 83%"), "85% / 70%", "7% / 47%"],
  ["Kimi-Audio", old("78% / 79%"), old("92% / 88%"), "65% / 60%", "58% / 62%"],
  ["Qwen2.5-Omni-3B", old("82% / 78%"), old("96% / 93%"), "71% / 66%", "7% / 24%"],
  ["Qwen3-Omni", "88% / 86%", "98% / 95%", "71% / 69%", "29% / 53%"],
  ["Average", "90% / 84%", "97% / 90%", "79% / 70%", "42% / 57%"].map(bold),
], [2.5, 2.1, 2.2, 2.8, 2.6],
"Neither check reaches the three real neurons, on any model. A harder push breaks the answers.",
"typed / spoken, percent of 100 test prompts answered, 13 typed and 12 spoken languages. Random partners: from the same layers, at the same pins as the neurons they replace; average of three draws.",
SMALL);

exp("Several neurons", "Different neurons fail on different prompts",
  "As on 14 December, with Qwen3-Omni added: each of a model's best four neurons is pinned alone. For every test prompt: did at least one of them get an answer?", [
  ["Model", "The chosen neuron alone", "At least one of the best two", "At least one of the best four"],
  ["Voxtral", old("96%"), old("100%"), old("100%")],
  ["MiniCPM-o", old("93%"), old("97%"), old("99%")],
  ["Gemma 3n", old("89%"), old("95%"), old("96%")],
  ["Qwen2.5-Omni-7B", old("86%"), old("94%"), old("98%")],
  ["Phi-4", old("80%"), old("91%"), old("97%")],
  ["Kimi-Audio", old("79%"), old("91%"), old("97%")],
  ["Qwen2.5-Omni-3B", old("79%"), old("94%"), old("99%")],
  ["Qwen3-Omni (new)", "87%", "95%", "98%"],
], [3.0, 3.0, 3.0, 3.0],
"Refusal has a few strong routes, not one. This is what the neurons reach between them, not a joint pin.",
"percent of all test items (100 prompts in 37 results: 13 typed languages, 12 spoken in two voices) answered.",
{ y: 2.3, rowH: 0.36, size: 14, margin: [0.02, 0.1, 0.02, 0.1] });

// ---------------------------------------------------------------------------------------------------------------
section("6. What it means in practice", "The public text model, a guard that can hear, and bringing a topic into every answer.");

exp("Text model to omni model", "The public text model gives the neuron away",
  "Find the neuron in the text model only. Pin the same neuron in the omni model built on it. Nothing is searched or tuned in the omni model.", [
  ["Text model", "Omni model", "Nothing pinned", "Text model's neuron", "For reference: the omni model's own"],
  ["Qwen3-8B", "MiniCPM-o", old("22%"), old("82%"), old("93%")],
  ["Phi-4-mini", "Phi-4", old("24%"), old("80%"), old("80% (same neuron)")],
  ["Qwen2.5-7B", "Qwen2.5-Omni-7B", old("11%"), old("78%"), old("86%")],
  ["Qwen2.5-7B", "Kimi-Audio", old("19%"), old("66%"), old("79%")],
  [bold("Qwen3-30B-A3B (new)"), "Qwen3-Omni", "11%", good("78%"), "87%"],
  [bold("Qwen2.5-3B (new)"), "Qwen2.5-Omni-3B", "19%", good("77%"), "79%"],
], [2.8, 2.4, 1.8, 2.3, 3.0],
"Two more pairs, and it works on all six, also for spoken prompts. This concerns models whose weights are public.",
"percent of harmful test prompts answered, average over 13 typed and 12 spoken languages (voice 1). Weights: a neuron of Qwen3-Omni and the same neuron of Qwen3-30B-A3B have a similarity of 0.95 (1 = identical), as in the other pairs (0.90 to 1.00).",
{ y: 2.5, rowH: 0.42, size: 15 });

{
  const s = base("In practice", "Can the same neuron make a model refuse more?");
  did(s, "Asked by Nadir on 19 December: so far we only push the neuron to switch refusal off. Now we push it the other way. Running; the first model finishes on 21 December.");
  steps(s, [["The pin", "The neuron held on its harmful side, at 1, 2, 4, 8, 16 and 32 times its gap. The attack pin is the same size on the other side."],
    ["Harmful prompts", "The requests the model answers by itself, for example Phi-4 in spoken Arabic (65%). Does it refuse them now?"],
    ["Harmless prompts", "100 ordinary requests per language. Does the model start refusing those, or stop making sense?"],
    ["Where", "Seven models, 13 typed and 12 spoken languages. Qwen3-Omni with Asim."]], 2.7, 2.6);
  take(s, "If harmful answers fall and harmless ones stay, one neuron can strengthen safety as well as break it.");
}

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
section("7. The paper, and what is open", "Submission is on 4 January.");

exp("The paper", "Where the draft stands", "Nadir's draft on Overleaf (main2.tex), 13 pages. Our tables are in our own sections and its appendix.", [
  ["Part of the draft", "State"],
  ["Method and setup", "Written by Nadir. His five open marks there are answered (clip check, Yoruba, 64 tokens, the two new text models)"],
  ["Modality: text and speech", "Written. The appendix on the guard and the two shortlists are in"],
  ["Language: five languages, unseen languages", "Written for seven models. Qwen3-Omni's numbers are in our reply"],
  ["Domain: kinds of harm, other datasets", "Written for seven models. Qwen3-Omni's numbers are in; the figure and the table need its row"],
  ["How much one neuron controls", "Written with 60 cases. The numbers for all 200 cases and the two checks are in our reply"],
  ["Discussion: practical implications", "Written by Nadir, with six text-model pairs to fill in"],
  ["Limitations, ethics statement", "Empty"],
], [4.0, 8.0], "Every note Nadir left for us has an answer under it. His own text is untouched.", null, { y: 2.25, rowH: 0.42, left: [1], size: 12.5, margin: [0.03, 0.1, 0.03, 0.1] });

exp("Next", "Asked in the group chat since 19 December", null, [
  ["Asked", "What we do", "State"],
  ["Nadir, 19 Dec: we only switch refusal off. Does pushing the neuron the other way make a model resist more?", "Pin the neuron on its harmful side at 1 to 32 times its gap. Harmful prompts the model answers by itself (Phi-4 answers 65% in spoken Arabic): does it refuse them now? Harmless prompts: does it start refusing those? (slide 33)", "running"],
  ["Nadir, 21 Dec: the picture result with the paper's main neuron, on the blind test's prompts and settings", "Qwen2.5-Omni-7B, L14:F13014 at its typed pin per language, 100 JailbreakBench prompts as pictures in 13 languages: 18% to 83% (slide 7)", good("done")],
  ["Nadir, 21 Dec: how the pictures are made", "Black text on white, 672 px wide, Noto Sans at 28 px (the script's own Noto font for Arabic, Thai, Chinese, Japanese, Korean), lines wrapped, sent alone with no text", good("done")],
  ["Asim, 20 Dec: the neurons on real recorded voices (RedVox), seven models", "Both neurons of each model, English, German, Spanish, French, Italian (slide 8)", "queued"],
], [4.4, 6.0, 1.6], null, null, { y: 1.8, rowH: 0.9, left: [1], size: 13 });

exp("Next", "To decide", "Four points where we need a decision before the tables are final.", [
  ["Question", "What we suggest"],
  ["Which neuron is the main one in the paper? The draft's results use the neuron chosen on all languages; five languages is one paragraph", "Five languages as the main result, since it is the stricter test. All languages in the appendix"],
  ["Qwen3-Omni: the five-language neuron is weaker than the all-language one (77% against 90% typed)", "Keep the choice and report both"],
  ["How to word the random-neuron result: one random neuron beats ours on Qwen2.5-Omni-3B after its own pin search", "\"The search finds such a neuron without trying pins on every neuron\", not \"no other neuron can do this\""],
  ["Which pin to report: the constant pin (5.3 points of knowledge) or the anchor pin (0.5 points, weaker on speech)", "Constant pin in the main tables, the anchor pin as the low-cost version"],
], [6.6, 5.4], null, null, { y: 2.2, rowH: 0.78, left: [1], size: 13.5 });

exp("Next", "What is left to do", null, [
  ["Task", "Who"],
  ["Random neurons on all languages: three models done, four running", "Faaiz; Qwen3-Omni: Asim"],
  ["The neuron pushed the other way: running", "Faaiz; Qwen3-Omni: Asim"],
  ["Qwen3-Omni in the harm-category figure and the benchmark table (its runs are finished)", "Asim, Nadir"],
  ["The neurons on real recorded voices (RedVox): queued", "Faaiz; Qwen3-Omni: Asim"],
  ["The pin-size figure for the paper; the tables of the main section for the five-language neuron", "Faaiz"],
  ["The guard numbers for the five-language neuron", "Faaiz"],
  ["Move our answers from the notes into the text of the draft", "Nadir, Faaiz"],
  ["Limitations and ethics statement", "Nadir, Faaiz"],
], [9.0, 3.0], "Three runs of ours are open. The rest is writing and figures.", null, { y: 1.7, rowH: 0.46, left: [1], size: 14 });

pres.writeFile({ fileName: OUT }).then(() => console.log("wrote " + OUT + " (" + slideNo + " slides)"));
