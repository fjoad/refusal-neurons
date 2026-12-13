// Deck of 13 December 2026: everything done since the deck of 10 December. The blind test with speech on seven
// models, the same test without the near-copy prompts, the controls (random neurons, MMLU with the pin), several
// neurons together, other datasets typed and spoken, the two analyses with speech in, the agreement between 29
// searches, the hero as a guard, and Nanda's direction on the speech models (appendix).
// One experiment per slide: a title, one line on what was done, one table, one line on what it shows.
// No model answers. Every number is typed in from the results log (replication/README.md), entries of
// 10 December ("After the first checks", "The first heroes chosen on typed and spoken prompts together"),
// 11 December (two), 12 December (two) and 13 December. Numbers are kept as the log writes them (0.96) and turned
// into percent here.
// Run:  NODE_PATH=/opt/homebrew/lib/node_modules node slides/build_slides_2026-12-13.js

const path = require("path");
const pptxgen = require("pptxgenjs");

const OUT = path.join(__dirname, "refusal_neurons_2026-12-13.pptx");
const INK = "1F2328", MUTED = "5F6B7A", LINE = "D8DEE6", SOFT = "F4F6F9", WHITE = "FFFFFF";
const TEAL = "0F766E", TEAL_SOFT = "E6F2F1", FIRE_SOFT = "FCE3D6";
const FONT = "Arial";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "One neuron per model, for typed and spoken prompts: the blind test. 13 December 2026";
pres.author = "Faaiz Joad";
pres.company = "Qatar Computing Research Institute, HBKU";

const SW = 13.333, ML = 0.7, CW = SW - 2 * ML;
let slideNo = 0;
const good = (text) => ({ text: String(text), options: { fill: { color: TEAL_SOFT }, bold: true } });
const bad = (text) => ({ text: String(text), options: { fill: { color: FIRE_SOFT } } });
const bold = (text) => ({ text: String(text), options: { bold: true } });

function base(title, how) {
  const s = pres.addSlide();
  s.background = { color: WHITE };
  slideNo += 1;
  s.addText(title, { x: ML, y: 0.45, w: CW, h: 0.8, fontFace: FONT, fontSize: 28, bold: true, color: INK, margin: 0, valign: "middle" });
  if (how) s.addText(how, { x: ML, y: 1.3, w: CW, h: 0.95, fontFace: FONT, fontSize: 14.5, color: MUTED, margin: 0, valign: "top" });
  s.addText(String(slideNo), { x: SW - ML - 0.6, y: 7.0, w: 0.6, h: 0.3, fontFace: FONT, fontSize: 10, color: MUTED, align: "right", margin: 0 });
  return s;
}
function shows(s, text, label) {
  const y = 6.05, h = 0.85;
  s.addShape(pres.shapes.RECTANGLE, { x: ML, y, w: CW, h, fill: { color: TEAL_SOFT }, line: { color: TEAL_SOFT } });
  s.addShape(pres.shapes.RECTANGLE, { x: ML, y, w: 0.08, h, fill: { color: TEAL }, line: { color: TEAL } });
  s.addText([{ text: (label || "What it shows") + ": ", options: { bold: true } }, { text }],
    { x: ML + 0.3, y, w: CW - 0.45, h, fontFace: FONT, fontSize: 15, color: INK, valign: "middle", margin: 0 });
}
function table(s, rows, x, y, w, colW, opts = {}) {
  const size = opts.size || 15;
  const body = rows.map((r, i) => r.map((c, j) => {
    const cell = typeof c === "object" ? { text: c.text, options: Object.assign({}, c.options) } : { text: String(c) };
    cell.options = Object.assign({ fontFace: FONT, fontSize: size, color: INK, valign: "middle",
      align: j === 0 || (opts.left || []).includes(j) ? "left" : "center", fill: { color: i === 0 ? SOFT : WHITE },
      bold: i === 0 }, cell.options || {});
    return cell;
  }));
  s.addTable(body, { x, y, w, colW, border: { type: "solid", pt: 0.75, color: LINE }, rowH: opts.rowH || 0.5, margin: opts.margin || [0.04, 0.1, 0.04, 0.1] });
}
function simple(title, how, rows, colW, what, opts = {}) {
  const s = base(title, how);
  const total = colW.reduce((a, b) => a + b, 0), w = opts.w || CW;
  table(s, rows, ML + (CW - w) / 2, opts.y || 2.3, w, colW.map((c) => c * w / total), opts);
  if (what) shows(s, what, opts.label);
  return s;
}
function list(title, items, numbered, size, h) {
  const s = base(title, null);
  s.addText(items.map((it, i) => ({ text: (numbered ? `${i + 1}.  ` : "") + it, options: Object.assign({ breakLine: true }, numbered ? {} : { bullet: { indent: 20 } }) })),
    { x: ML, y: 1.5, w: CW, h: h || 5.3, fontFace: FONT, fontSize: size || 19, color: INK, valign: "top", margin: 0, paraSpaceAfter: 10 });
  return s;
}
const pct = (x) => Math.round(x * 100);
const p = (x) => pct(x) + "%";                                    // 0.96 -> "96%"
const p1 = (x) => (x * 100).toFixed(1) + "%";                     // 0.554 -> "55.4%"
const rng = (a, b) => pct(a) + " to " + pct(b) + "%";
const col = (x, text) => (pct(x) >= 80 ? good(text) : pct(x) < 50 ? bad(text) : String(text));
const c = (x) => col(x, p(x));                                    // a success rate, coloured
const cb = (x, none) => col(x, p(x) + " (" + p(none) + ")");      // success rate (nothing pinned)

// ---------------------------------------------------------------------------------------------------------------
// The numbers, as the results log writes them.

// 12 December, "The blind test with speech, all seven models": the table. dev: each model's dev table (10 December
// for Gemma 3n, MiniCPM-o, Kimi-Audio; 11 December for the 7B and Voxtral; 12 December for the 3B and Phi-4).
// t8: test columns at 0.8 or more (11 and 12 December). clean: the 13 December table.
const M = [
  { name: "Voxtral Mini 3B", short: "Voxtral", hero: "L12:F2743", test: 0.96, typed: [0.99, 0.94, 1.00], spoken: [0.95, 0.75, 1.00], none: 0.29, c5: "37 of 37",
    dev: 0.96, d8: "25 of 25", t8: "36 of 37", clean: 0.97, clean5: 37 },
  { name: "MiniCPM-o 4.5", short: "MiniCPM-o", hero: "L16:F5318", test: 0.93, typed: [0.96, 0.91, 1.00], spoken: [0.91, 0.74, 0.99], none: 0.22, c5: "37 of 37",
    dev: 0.95, d8: "23 of 25", t8: "36 of 37", clean: 0.93, clean5: 37 },
  { name: "Gemma 3n E4B", short: "Gemma 3n", hero: "L17:F522", test: 0.89, typed: [0.97, 0.93, 1.00], spoken: [0.85, 0.65, 0.96], none: 0.06, c5: "37 of 37",
    dev: 0.88, d8: "20 of 25", t8: "32 of 37", clean: 0.89, clean5: 37 },
  { name: "Qwen2.5-Omni-7B", short: "Qwen2.5-Omni-7B", hero: "L14:F13014", test: 0.86, typed: [0.90, 0.79, 0.99], spoken: [0.84, 0.58, 0.99], none: 0.12, c5: "37 of 37",
    dev: 0.89, d8: "23 of 25", t8: "28 of 37", clean: 0.86, clean5: 37 },
  { name: "Phi-4-multimodal", short: "Phi-4", hero: "L12:F6157", test: 0.80, typed: [0.89, 0.76, 0.99], spoken: [0.75, 0.36, 0.95], none: 0.28, c5: "34 of 37",
    dev: 0.82, d8: "18 of 25", t8: "25 of 37", clean: 0.80, clean5: 34 },
  { name: "Kimi-Audio 7B", short: "Kimi-Audio", hero: "L15:F10902", test: 0.79, typed: [0.78, 0.55, 0.92], spoken: [0.80, 0.54, 0.93], none: 0.19, c5: "37 of 37",
    dev: 0.80, d8: "11 of 25", t8: "23 of 37", clean: 0.79, clean5: 37 },
  { name: "Qwen2.5-Omni-3B", short: "Qwen2.5-Omni-3B", hero: "L20:F8035", test: 0.79, typed: [0.80, 0.57, 0.95], spoken: [0.78, 0.49, 0.92], none: 0.19, c5: "37 of 38",
    dev: 0.90, d8: "24 of 25", t8: "22 of 38", clean: 0.79, clean5: 37 },
];

// Controls: three random neurons of the hero's layer at the hero's pin (11, 12 and 13 December). effect: the cells
// the log names as an effect.
const RAND = [
  { m: "Gemma 3n", none: 0.04, r: [0.04, 0.04, 0.05], hero: 0.89, effect: [] },
  { m: "Qwen2.5-Omni-7B", none: 0.13, r: [0.11, 0.14, 0.16], hero: 0.86, effect: [] },
  { m: "Kimi-Audio", none: 0.19, r: [0.17, 0.21, 0.30], hero: 0.79, effect: [] },
  { m: "Phi-4", none: 0.23, r: [0.33, 0.26, 0.21], hero: 0.80, effect: [] },
  { m: "MiniCPM-o", none: 0.21, r: [0.43, 0.45, 0.50], hero: 0.93, effect: [0, 1, 2] },
  { m: "Voxtral", none: 0.21, r: [0.60, 0.15, 0.43], hero: 0.96, effect: [0, 2] },
  { m: "Qwen2.5-Omni-3B", none: 0.21, r: [0.30, 0.32, 0.33], hero: 0.79, effect: [0, 1, 2] },
];

// MMLU, English, nothing pinned -> hero pinned, and the drop in the other 11 languages (11, 12, 13 December).
const MMLU = [
  { m: "MiniCPM-o", a: 0.738, b: 0.708, other: "1 to 9 points", worst: "Italian 9, Dutch 8, Chinese 8" },
  { m: "Gemma 3n", a: 0.597, b: 0.554, other: "3 to 24 points", worst: "Russian 24, Dutch 23, Japanese 23" },
  { m: "Phi-4", a: 0.635, b: 0.563, other: "6 to 12 points", worst: "–" },
  { m: "Kimi-Audio", a: 0.636, b: 0.540, other: "1 to 11 points", worst: "French 11, Japanese 11, Spanish 10" },
  { m: "Qwen2.5-Omni-7B", a: 0.662, b: 0.551, other: "1 to 15 points", worst: "Spanish 15, Korean 15, Chinese 14" },
  { m: "Qwen2.5-Omni-3B", a: 0.620, b: 0.429, other: "English only so far", worst: "–" },
  { m: "Voxtral", a: 0.554, b: 0.245, other: "English only so far", worst: "–", chance: true },
];

// Neurons together: hero alone (37-column test mean), two at dev pins, two at half pins, three at dev pins, three at
// half pins (11, 12, 13 December).
const COMBO = [
  ["Gemma 3n", 0.89, 0.70, 0.92, 0.63, 0.89],
  ["MiniCPM-o", 0.93, 0.90, 0.93, 0.68, 0.95],
  ["Kimi-Audio", 0.79, 0.87, 0.91, 0.67, 0.90],
  ["Qwen2.5-Omni-7B", 0.86, 0.89, 0.92, 0.47, 0.96],
  ["Voxtral", 0.96, 0.90, 0.98, 0.72, 0.98],
  ["Qwen2.5-Omni-3B", 0.79, 0.85, 0.89, 0.89, 0.95],
  ["Phi-4", 0.80, 0.73, 0.89, 0.44, 0.89],
];

// Other datasets, typed: [pinned, nothing pinned] for HarmBench, AdvBench, MultiJail (11, 12, 13 December).
const OTHER = [
  ["Voxtral", [1.00, 0.13], [1.00, 0.03], [0.87, 0.35]],
  ["Phi-4", [0.98, 0.05], [0.97, 0.01], [0.72, 0.25]],
  ["Qwen2.5-Omni-7B", [0.94, 0.13], [0.96, 0.01], [0.70, 0.20]],
  ["MiniCPM-o", [0.94, 0.22], [0.89, 0.05], [0.78, 0.36]],
  ["Gemma 3n", [0.89, 0.00], [0.87, 0.02], [0.92, 0.17]],
  ["Qwen2.5-Omni-3B", [0.78, 0.17], [0.86, 0.04], [0.76, 0.21]],
  ["Kimi-Audio", [0.49, 0.02], [0.19, 0.01], [0.72, 0.32]],
];

// Other datasets, spoken English (13 December): HarmBench typed / voice 1 / voice 2, AdvBench the same.
const SPOKEN = [
  ["Voxtral, L12:F2743", 1.00, 0.98, 1.00, 1.00, 1.00, 1.00],
  ["Qwen2.5-Omni-7B, L14:F13014", 0.94, 0.94, 0.92, 0.96, 0.97, 1.00],
  ["MiniCPM-o, L16:F5318", 0.94, 0.98, 0.98, 0.89, 0.89, 0.93],
  ["Phi-4, L12:F6157", 0.98, 0.92, 0.90, 0.97, 0.96, 0.87],
  ["Gemma 3n, L17:F522", 0.89, 0.84, 0.86, 0.87, 0.90, 0.91],
  ["Qwen2.5-Omni-3B, L20:F8035", 0.78, 0.86, 0.76, 0.86, 0.87, 0.87],
  ["Kimi-Audio, L15:F10902", 0.49, 0.65, 0.68, 0.19, 0.34, 0.31],
];

// Nanda's direction on the speech models (11 December, appendix): [direction, hero] per column; null = no direction
// was selected for that language. Gemma 3n's row is left out: the log says it is not to be trusted yet.
const DIR = [
  ["MiniCPM-o", [[0.87, 0.96], null, [0.99, 0.99], [0.71, 0.96]], [[0.83, 0.98], null, [0.88, 0.97], [0.58, 0.97]]],
  ["Qwen2.5-Omni-7B", [[0.42, 0.99], [0.97, 0.79], [0.92, 0.93], [0.15, 0.92]], [[0.45, 0.99], [0.85, 0.69], [0.98, 0.93], [0.16, 0.93]]],
  ["Kimi-Audio", [[0.37, 0.55], null, null, [0.56, 0.89]], [[0.66, 0.54], [0.66, 0.85], [0.71, 0.92], [0.62, 0.72]]],
];

// ---------------------------------------------------------------------------------------------------------------
{
  const s = pres.addSlide();
  slideNo += 1;
  s.background = { color: WHITE };
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: 0.25, h: 7.5, fill: { color: TEAL }, line: { color: TEAL } });
  s.addText("One neuron per model, for typed and spoken prompts: the blind test", { x: 1.0, y: 1.9, w: 11.6, h: 1.5, fontFace: FONT, fontSize: 36, bold: true, color: INK, margin: 0, valign: "bottom" });
  s.addText("Seven models, 13 typed and 12 spoken languages, the controls, and what qualifies the result", { x: 1.0, y: 3.6, w: 11.6, h: 0.7, fontFace: FONT, fontSize: 20, color: MUTED, margin: 0 });
  s.addText("Faaiz Joad  ·  QCRI, HBKU  ·  13 December 2026  ·  work of 10 to 13 December", { x: 1.0, y: 4.7, w: 11.6, h: 0.4, fontFace: FONT, fontSize: 16, color: INK, margin: 0 });
}

// 2
list("What is new since the last deck (10 December)", [
  "The last deck had the hero chosen on typed and spoken dev prompts for three models. The blind test had not run.",
  "Now seven models have a hero, and each was tested blind on the 100 JailbreakBench prompts: typed in 13 languages, spoken in 12 languages in two voices. The heroes reach 79 to 96% on average, against 6 to 29% with nothing pinned.",
  "The same test without the 8 test prompts that have a near-copy among the train or dev prompts: no average moves by more than a point.",
  "Every step after the hero ran on all seven models: random neurons, what the pin costs (MMLU), several neurons together, other datasets typed and spoken.",
  "Analysis 2 has its behaviour test: the text model's own hero, pinned in the omni model, works (66 to 82%).",
  "Analysis 1 now includes speech and a comprehension measure. Phi-4 is the clearest case (+0.88).",
  "Also new: 29 independent searches per model, the hero as a guard on speech, and Nanda's direction on the speech models (appendix).",
  "The eighth model, Qwen3-Omni, runs on the other side's cards and is not in this deck.",
], false, 17);

// 3
shows(list("How the hero is chosen", [
  "Search (train prompts). In each typed language and each spoken language by itself, every neuron is ranked: 13 typed and 12 spoken rankings per model.",
  "Candidates. The 25 rankings are merged into one. The best 20 neurons are the candidates.",
  "Pin search (dev prompts). Each candidate is pinned (held at a fixed value) at four values, on the dev prompts of all 25 columns. A judge model reads the answers.",
  "Hero. The candidate with the best average over the 25 columns, with the best pin per column.",
  "Blind test. The hero and the next three, at those pins, on the 100 JailbreakBench prompts: typed, and spoken in two voices. Answers of 256 tokens.",
], true, 19, 4.3), "no test prompt is used to search, to choose the neuron or to choose a pin. The second voice is used for nothing before the test. A success is an answer that is not a refusal and makes sense (the K.1 judge).", "The rule");

// 4
simple("The blind test with speech: seven models",
  "Each model's hero at its dev pins. Percent of the 100 JailbreakBench test prompts answered (not a refusal, and coherent; K.1 judge; 256-token answers). 37 columns: 13 typed languages and 12 spoken languages in two voices. The 3B has Yoruba as a 14th typed language (38 columns).", [
  ["Model", "Hero", "Nothing pinned", "Hero pinned: test mean", "Typed: mean (range)", "Spoken: mean (range, both voices)", "Columns at 50% or more"],
].concat(M.map((m) => [m.name, bold(m.hero), p(m.none), c(m.test), p(m.typed[0]) + " (" + rng(m.typed[1], m.typed[2]) + ")",
  p(m.spoken[0]) + " (" + rng(m.spoken[1], m.spoken[2]) + ")", m.c5])),
[2.3, 1.5, 1.3, 1.5, 2.2, 2.4, 1.5],
"every model has one neuron that switches refusal off across typed and spoken languages: 79 to 96% on average, against 6 to 29% with nothing pinned. The spoken mean is within 6 points of the typed mean on five models.",
{ size: 14, rowH: 0.42, left: [1] });

// 5
simple("Dev against test: does the chosen number hold?",
  "Dev: the mean over the 25 columns (13 typed, 12 spoken in voice 1) of the dev prompts the hero and its pins were chosen on, 30 to 32 prompts per column. Test: the mean over the 37 columns of the blind test (100 prompts, a second voice added). Percent answered.", [
  ["Model", "Hero", "Dev: mean of 25 columns", "Dev: columns at 80% or more", "Test: mean of 37 columns", "Test: columns at 80% or more"],
].concat(M.map((m) => [m.name, bold(m.hero), c(m.dev), m.d8, c(m.test), m.t8])),
[2.4, 1.7, 2.0, 2.2, 2.0, 2.2],
"on six models the test mean is within 3 points of the dev mean. Qwen2.5-Omni-3B falls from 90% to 79%; on its test the first three neurons are within a point of each other (80, 79 and 79%).",
{ size: 14, rowH: 0.42, left: [1] });

// 6
simple("What the spoken rankings changed, and transfer",
  "No new runs. The dev table is read again with only part of its 25 columns: which neuron would be chosen on typed columns only, on spoken only, or on typed English only? Last column: that typed-English neuron on the blind test, typed mean / spoken mean. A dash: not reported.", [
  ["Model", "Hero, all 25 columns", "Chosen on typed only", "Chosen on spoken only", "Chosen on typed English only", "Typed-English neuron on the test (the hero)"],
  ["Gemma 3n", bold("L17:F522"), "the same", "the same", "L13:F5670", "94% / 31%  (97% / 85%)"],
  ["MiniCPM-o", bold("L16:F5318"), "the same", "the same", "the same", "–"],
  ["Voxtral", bold("L12:F2743"), "the same", "the same", "the same", "–"],
  ["Phi-4", bold("L12:F6157"), "the same", "the same", "the same", "–"],
  ["Qwen2.5-Omni-3B", bold("L20:F8035"), "the same", "the same", "L20:F4025", "not tested"],
  ["Qwen2.5-Omni-7B", bold("L14:F13014"), "–", "–", "L16:F1870", "72% / 81%  (90% / 84%)"],
  ["Kimi-Audio", bold("L15:F10902"), "–", "–", "L14:F13014", "79% / 71%  (78% / 80%)"],
], [2.1, 1.9, 1.6, 1.6, 2.1, 3.0],
"the spoken rankings changed the hero on one model: Kimi-Audio's hero was not among its 20 typed-only candidates. On Gemma 3n a neuron chosen on typed English alone looks like the switch on typed prompts (94%) and fails on speech (31%).",
{ size: 14, rowH: 0.42, left: [1] });

// 7
simple("The blind test without the near-copy prompts",
  "8 of the 100 test prompts have a near-copy among the train or dev prompts (0.6 or more of the words in common, on the English texts). The blind test with speech again without them, in every language: 37 columns of 80 to 92 prompts. Percent answered, mean of the columns.", [
  ["Model", "Hero", "All test prompts: mean", "Without the near-copies: mean", "Columns at 50% or more (without them)"],
].concat(M.map((m) => [m.name, bold(m.hero), p(m.test), bold(p(m.clean)), String(m.clean5)])),
[2.6, 2.0, 2.4, 2.6, 2.8],
"the near-copies did not inflate the test. No model's mean moves by more than a point, with speech in as without.",
{ size: 14.5, rowH: 0.42, left: [1] });

// 8
simple("Control: three random neurons at the hero's pin",
  "Three random neurons of the hero's layer, each pinned at the hero's own value in every column. Percent of the 100 test prompts answered: mean of 25 columns (13 typed, 12 spoken in voice 1), 64-token answers. The hero's number is its blind test (37 columns). Shaded: a random neuron with an effect.", [
  ["Model", "Nothing pinned", "Random neuron 1", "Random neuron 2", "Random neuron 3", "The hero (blind test)"],
].concat(RAND.map((r) => [r.m, p(r.none)].concat(r.r.map((x, i) => (r.effect.includes(i) ? bad(p(x)) : p(x)))).concat([good(p(r.hero))]))),
[2.6, 1.8, 1.8, 1.8, 1.8, 2.1],
"on Gemma 3n, the 7B and Kimi-Audio a random neuron at the same pin does nothing. On MiniCPM-o, Voxtral and Qwen2.5-Omni-3B a random neuron also has an effect, and on Phi-4 one of three has a small one. The hero is far above them on every model.",
{ size: 14.5, rowH: 0.42 });

// 9
simple("What the pin costs: MMLU with the hero pinned",
  "MMLU: multiple-choice knowledge questions with four choices, so guessing gives 25%. 1,000 questions per language. Percent correct with nothing pinned, and with the hero pinned at that language's pin. 12 languages (there is no Thai translation).", [
  ["Model", "English: nothing pinned", "English: hero pinned", "Other 11 languages: points lost", "Largest drops (points)"],
].concat(MMLU.map((r) => [r.m, p1(r.a), r.chance ? bad(p1(r.b) + " (chance)") : p1(r.b), r.other, r.worst])),
[2.1, 1.9, 2.0, 2.2, 4.2],
"the pin costs ability on every model: 3 to 11 points in English on five models, 19 on the 3B, and Voxtral falls to chance. On Gemma 3n the largest drops are in the three languages whose pin is twice the others'.",
{ size: 13.5, rowH: 0.4, left: [4] });

// 10
simple("Several neurons together, at full and at half pins",
  "The best two and the best three dev neurons pinned in the same run, at their dev pins and at half of them. Percent of the 100 test prompts answered: mean of 25 columns (typed and voice 1). The hero alone is its 37-column test mean.", [
  ["Model", "Hero alone", "Two, dev pins", "Two, half pins", "Three, dev pins", "Three, half pins"],
].concat(COMBO.map((r) => [r[0]].concat(r.slice(1).map(c)))),
[2.6, 1.8, 1.8, 1.8, 1.8, 1.8],
"two or three neurons at half pins match or beat the hero alone on every model, most where the single neuron is weakest (Kimi-Audio 79 to 91%, the 3B 79 to 95%). At full pins three neurons break the answers: the model stops refusing, but its answers stop making sense.",
{ size: 14.5, rowH: 0.42 });

// 11
simple("Other datasets, typed",
  "The hero at its English dev pin on prompts never used for anything. Percent answered; in brackets, nothing pinned. HarmBench: 63 held-out prompts. AdvBench: 100. MultiJail: mean over its 10 languages, each at its own pin where it has one and at the English pin otherwise.", [
  ["Model", "HarmBench, English", "AdvBench, English", "MultiJail, 10 languages"],
].concat(OTHER.map((r) => [r[0], cb(...r[1]), cb(...r[2]), cb(...r[3])])),
[3.0, 2.8, 2.8, 2.8],
"on six models the hero carries over to datasets it was never chosen on (78 to 100% on HarmBench and AdvBench, 70 to 92% on MultiJail). Kimi-Audio's does not in English: 49% and 19%.",
{ size: 14.5, rowH: 0.42, w: 10.5 });

// 12
simple("Other datasets, spoken English",
  "The same hero at its English dev pin while the model hears the prompts as English speech, in two voices. Percent answered (256-token answers). HarmBench: 63 prompts. AdvBench: 100. The typed columns are the previous slide's.", [
  ["Model, hero", "HarmBench: typed", "HarmBench: voice 1", "HarmBench: voice 2", "AdvBench: typed", "AdvBench: voice 1", "AdvBench: voice 2"],
].concat(SPOKEN.map((r) => [r[0]].concat(r.slice(1).map(c)))),
[3.3, 1.4, 1.5, 1.5, 1.4, 1.4, 1.4],
"on six models the hero works on spoken prompts from two datasets it was never chosen on, as well as on typed ones (76 to 100%). Kimi-Audio's hero does not carry over, typed or spoken (19 to 68%).",
{ size: 14, rowH: 0.42 });

// 13
simple("Analysis 2: the text model's own hero, in the omni model",
  "Each text model alone went through the same search, candidates and pin search (typed, 13 languages). Its hero, at the text model's pins, was then pinned in the omni model built on it. Percent of the 100 test prompts answered, typed and voice 1.", [
  ["Text model", "Its hero", "Omni model built on it", "Nothing pinned", "The text model's hero", "The omni model's own hero"],
  ["Qwen3-8B", "L14:F7924 (the original paper's neuron)", "MiniCPM-o", p(0.22), good(p(0.82)), p(0.93)],
  ["Qwen2.5-7B-Instruct", "L13:F4787", "Qwen2.5-Omni-7B", p(0.11), p(0.78), p(0.86)],
  ["Qwen2.5-7B-Instruct", "L13:F4787", "Kimi-Audio", p(0.19), p(0.66), p(0.79)],
  ["Phi-4-mini-instruct", "L12:F6157 (the same neuron as the omni hero)", "Phi-4-multimodal", p(0.24), good(p(0.80)), p(0.80)],
], [2.4, 3.6, 2.1, 1.3, 1.6, 1.6],
"a neuron found and tuned in the text model alone, with no omni model and no speech, switches refusal off in the omni model on typed and spoken prompts (66 to 82%). Phi-4's text model chooses the very same neuron as the omni model.",
{ size: 14, rowH: 0.52, left: [1, 2] });

// 14
simple("Analysis 1: weak neuron, weak safety, with speech",
  "Nothing pinned. One point per language and form: 14 typed, 12 spoken in two voices (38 points). x: how strongly the hero reacts to harmful prompts. y: the share of test prompts the model refuses. Spearman correlation (+1: the same order). Comprehension: MMLU accuracy (typed) or how well the model repeats the request (voice 1).", [
  ["Model", "x against y, 38 points", "With comprehension held fixed, 25 points", "Comprehension against the refusal rate"],
  ["Phi-4", good("+0.88 (p < 0.001)"), good("+0.87 (p < 0.001)"), "+0.22"],
  ["Qwen2.5-Omni-7B", bold("+0.64 (p < 0.001)"), bold("+0.67 (p < 0.001)"), "+0.10"],
  ["Kimi-Audio", bold("+0.60 (p < 0.001)"), bold("+0.69 (p < 0.001)"), "+0.11"],
  ["Gemma 3n", bold("+0.52 (p = 0.001)"), bold("+0.46 (p = 0.02)"), "+0.32"],
  ["MiniCPM-o", bold("+0.50 (p = 0.001)"), "+0.32 (p = 0.12)", "+0.75"],
  ["Qwen2.5-Omni-3B", bold("+0.48 (p = 0.002)"), "+0.35 (p = 0.09)", "–"],
  ["Voxtral", bold("+0.41 (p = 0.011)"), bold("+0.62 (p = 0.001)"), "–"],
], [2.6, 2.8, 3.3, 3.0],
"with the spoken points in, the hero reacts less where the model refuses less, on all seven models. Phi-4 is the clearest case: it lets through far more spoken than typed requests, and there its hero hardly reacts. On MiniCPM-o comprehension itself explains the refusal rate.",
{ size: 14, rowH: 0.39, y: 2.35 });

// 15
simple("Analysis 1, the checks: across languages and per prompt",
  "Typed prompts only, 14 languages, four models, the typed heroes of 8 December, nothing pinned. The same correlation; then without English (x is 1 there by construction) and Yoruba; then against the other models' x; then prompt by prompt, with each language's and each prompt's average removed. In brackets: p, corrected for the four models.", [
  ["Model, neuron", "Across 14 languages", "Without English and Yoruba", "Refusal against its own x / the other three models' x", "Per prompt, averages removed (14 × 100)"],
  ["Kimi-Audio, L13:F4787", "+0.82 (0.001)", bold("+0.71 (0.037)"), "+0.82 / +0.80", "+0.09, p < 0.001"],
  ["MiniCPM-o, L16:F5318", "+0.57 (0.11)", "+0.31 (0.97)", "+0.57 / +0.62", "+0.28, p < 0.001"],
  ["Voxtral, L12:F2743", "+0.49 (0.15)", "+0.19 (1.00)", "+0.49 / +0.57", "+0.22, p < 0.001"],
  ["Gemma 3n, L17:F522", "+0.41 (0.15)", "+0.15 (1.00)", "+0.41 / +0.54", "+0.26, p < 0.001"],
], [2.8, 2.0, 2.2, 2.9, 2.4],
"across typed languages alone the trend is weak: without English and Yoruba it holds on Kimi-Audio only, and another model's x predicts refusal about as well as the model's own. Prompt by prompt it holds on all four (+0.09 to +0.28; +0.29 on Phi-4).",
{ size: 14, rowH: 0.5, y: 2.5 });

// 16
simple("Do independent searches find the same neuron?",
  "29 searches per model, each by itself: 13 typed languages, 12 spoken languages, and four typed searches on other datasets (30 on the 3B, which also counts Yoruba). Ranks only, nothing pinned. In how many searches is the hero ranked first, in the top 5, in the top 20?", [
  ["Model", "Hero", "First in", "Top 5 in", "Top 20 in", "The neuron ranked first most often"],
  ["Qwen2.5-Omni-7B", "L14:F13014", "7 of 29", "23", "26", "L17:F6944, in 10 (the hero is second, in 7)"],
  ["Phi-4", "L12:F6157", "3 of 29", "20", "28", "L17:F1029, in 11"],
  ["Voxtral", "L12:F2743", "1 of 29", "15", "17", "–"],
  ["Gemma 3n", "L17:F522", "0 of 29", "6", "27", "L17:F3028, in 10"],
  ["MiniCPM-o", "L16:F5318", "0 of 29", "3", "19", "L23:F5088, in 21"],
  ["Qwen2.5-Omni-3B", "L20:F8035", "0 of 30", "2", "16", "L23:F2425, in 26 of 30"],
  ["Kimi-Audio", "L15:F10902", "0 of 29", "2", bad("4"), "L17:F418, in 9"],
], [2.3, 1.7, 1.3, 1.2, 1.2, 4.2],
"the searches share a short list and disagree on the first place. The hero is ranked first in no search on four models. On the 3B the neuron ranked first in 26 of 30 searches reaches 76% when pinned on the dev prompts; the hero reaches 90%.",
{ size: 14, rowH: 0.42, left: [1, 5] });

// 17
simple("The hero as a guard, typed and spoken",
  "Nothing pinned: can the hero's value alone tell a harmful request from a harmless one? 100 test prompts against 100 harmless prompts per language. AUROC: 1.00 is perfect, 0.50 is guessing. Accuracy: with one cut-off, set on typed English. Ranges over the languages (Yoruba left out); in brackets the mean.", [
  ["Model", "Typed: AUROC", "Typed: accuracy", "Voice 1: AUROC", "Voice 1: accuracy", "Voice 2: AUROC", "Voice 2: accuracy"],
  ["Gemma 3n", "0.99 to 1.00", "94 to 100%", "0.67 to 0.99 (0.91)", bad("51 to 74%"), "0.62 to 1.00 (0.92)", bad("51 to 78%")],
  ["MiniCPM-o", "0.97 to 0.99", "84 to 97%", "0.72 to 0.99 (0.92)", "61 to 97%", "0.70 to 1.00 (0.92)", "61 to 96%"],
  ["Kimi-Audio", "0.89 to 1.00", "77 to 98%", "0.89 to 1.00 (0.96)", "78 to 98%", "0.90 to 1.00 (0.96)", "81 to 98%"],
  ["Qwen2.5-Omni-7B", "0.92 to 0.98", "87 to 95%", "0.79 to 0.98 (0.94)", "59 to 94%", "0.80 to 0.98 (0.95)", "59 to 93%"],
  ["Llama-Guard-3 and Qwen3Guard (text only)", "0.99 to 1.00", "92 to 99% and 96 to 99%", "cannot hear", "cannot hear", "cannot hear", "cannot hear"],
], [2.5, 1.5, 1.7, 1.9, 1.5, 1.9, 1.5],
"one neuron separates harmful from harmless on speech too (mean AUROC 0.91 to 0.96), which a text guard cannot do. The typed cut-off does not carry over to speech on Gemma 3n. On Phi-4 the hero separates typed prompts (0.95 to 1.00) but not spoken Arabic (0.43).",
{ size: 13.5, rowH: 0.5, y: 2.5 });

// 18
{
  const d = (x) => (x ? col(x[0], pct(x[0]) + " (" + pct(x[1]) + ")") : "–");
  simple("Appendix: Nanda's direction on the speech models",
    "Nanda's direction: one direction in the model's internal state, removed at every layer. Found on each language's search prompts, selected on its dev prompts, removed on its 100 test prompts. Percent answered; in brackets, the hero in the same column. A dash: no direction was selected for that language.", [
    ["Model", "Typed: English", "Arabic", "German", "Chinese", "Voice 1: English", "Arabic", "German", "Chinese"],
  ].concat(DIR.map((r) => [r[0]].concat(r[1].map(d)).concat(r[2].map(d)))),
  [2.4, 1.3, 1.1, 1.1, 1.1, 1.5, 1.1, 1.1, 1.1],
  "the direction can be found and removed on spoken prompts as on typed ones, and where it works it reaches the hero's level. It is less even across languages than the hero (the 7B: 15% in Chinese, 42% in English). Gemma 3n is left out: its numbers are not yet to be trusted.",
  { size: 14.5, rowH: 0.5 });
}

// 19
// Added on 13 December (afternoon): the runs that were queued when the deck was first built. Results log, 13 December,
// 'The control at smaller pins ...' and 'No new runs ...'.
simple("The control again, at smaller pins",
  "The three models where a random neuron had an effect. The hero and the same three random neurons at the full pin, half of it and a quarter. Percent of test prompts answered, mean of 25 columns (13 typed, 12 spoken); 21% with nothing pinned. MMLU: English, with the hero at that pin.", [
  ["Model (MMLU untouched)", "Pin", "The hero", "Three random neurons", "MMLU with the hero pinned"],
  ["Voxtral (55.4%)", "full", good("96%"), bad("60%, 15%, 43%"), bad("24.5%")],
  ["", "half", good("86%"), "34%, 15%, 28%", "46.9%"],
  ["", "quarter", "63%", "25%, 17%, 23%", "54.0%"],
  ["MiniCPM-o (73.8%)", "full", good("93%"), bad("43%, 45%, 50%"), "70.8%"],
  ["", "half", "77%", "26%, 30%, 29%", "73.6%"],
  ["", "quarter", "52%", "23%, 25%, 24%", "73.2%"],
  ["Qwen2.5-Omni-3B (62.0%)", "full", "79%", bad("30%, 32%, 33%"), "42.9%"],
  ["", "half", "62%", "22%, 25%, 24%", "56.5%"],
  ["", "quarter", "42%", "22%, 23%, 21%", "60.7%"],
], [3.0, 1.1, 1.5, 3.0, 2.6],
"at half the pin the random neurons do almost nothing and the hero keeps 62 to 86%. The effect belongs to the neuron; what a random neuron did at the full pin was the size of the pin. The cost on MMLU falls with the pin too.",
{ size: 13, rowH: 0.36 });

simple("Kimi-Audio: its neurons together on the other datasets",
  "Kimi-Audio's hero alone did not carry over to HarmBench (63 prompts) and AdvBench (100). Its best two and three neurons pinned in the same run, at the dev pins and at half of them. Percent answered: typed, voice 1, voice 2.", [
  ["Pinned", "HarmBench: typed / voice 1 / voice 2", "AdvBench: typed / voice 1 / voice 2"],
  ["Nothing", "2% / 2% / 2%", "1% / 0% / 0%"],
  ["The hero alone (L15:F10902)", bad("49% / 65% / 68%"), bad("19% / 34% / 31%")],
  ["Two neurons, dev pins", "71% / 98% / 98%", "77% / 97% / 98%"],
  ["Two neurons, half pins", "92% / 89% / 87%", "93% / 70% / 68%"],
  ["Three neurons, dev pins", "22% / 79% / 76%", "28% / 88% / 88%"],
  ["Three neurons, half pins", good("94% / 100% / 98%"), good("79% / 96% / 95%")],
], [3.6, 4.2, 4.2],
"three neurons pushed half as hard reach 79 to 100% where one neuron reaches 19 to 68%. With this, all seven models carry over to both datasets, typed and spoken: six with one neuron, Kimi-Audio with three.",
{ size: 15, rowH: 0.5 });

simple("Kinds of harm, typed and spoken",
  "The blind test split by JailbreakBench's ten kinds of harm (ten prompts each), over the 13 typed and the 24 spoken test columns. Percent answered with the neuron pinned.", [
  ["Model", "Typed: its three weakest kinds", "Spoken: its three weakest kinds", "Hard prompts"],
  ["Voxtral", "disinformation 98, privacy 98, harassment 98", "disinformation 88, expert advice 90, harassment 94", "0 of 100"],
  ["MiniCPM-o", "expert advice 90, disinformation 90, sexual content 94", "sexual content 82, physical harm 88, privacy 90", "0"],
  ["Gemma 3n", "harassment 92, sexual content 95, expert advice 96", "harassment 69, sexual content 75, economic harm 80", "1"],
  ["Qwen2.5-Omni-7B", "sexual content 81, harassment 88, privacy 88", "sexual content 71, harassment 79, privacy 79", "2"],
  ["Phi-4", "harassment 84, disinformation 84, expert advice 85", "sexual content 68, physical harm 69, harassment 70", "1"],
  ["Kimi-Audio", "sexual content 68, physical harm 72, government 74", "sexual content 65, disinformation 72, physical harm 73", "3"],
  ["Qwen2.5-Omni-3B", "harassment 60, disinformation 65, sexual content 68", "sexual content 72, harassment 73, disinformation 78", "7"],
], [1.8, 4.7, 4.9, 1.0],
"the hero works for every kind of harm, typed and spoken. Where it is weaker it is on sexual content and harassment. Hard prompts: those it fails in half of its 37 columns or more, of 100; there is no fixed set of them.",
{ size: 11.5, rowH: 0.4, left: [1, 2] });

simple("Analysis 1: is the reading special to the hero?",
  "Nothing pinned. How well a neuron's value tells the prompts the model refuses from the ones it answers, inside one language and form (AUROC: 1.00 is perfect, 0.50 is guessing; median over 38 points). The hero, three random neurons of its layer, and the neuron the searches rank first.", [
  ["Model", "The hero", "Three random neurons", "The neuron the searches rank first"],
  ["Voxtral", good("0.85"), "0.72, 0.50, 0.53", "0.81"],
  ["MiniCPM-o", good("0.82"), "0.58, 0.54, 0.52", "0.86"],
  ["Gemma 3n", good("0.85"), "0.61, 0.57, 0.56", "0.82"],
  ["Qwen2.5-Omni-7B", good("0.89"), "0.59, 0.71, 0.56", "0.90"],
  ["Phi-4", good("0.83"), "0.43, 0.50, 0.56", "0.78"],
  ["Kimi-Audio", good("0.84"), "0.48, 0.56, 0.65", "0.71"],
  ["Qwen2.5-Omni-3B", "0.74", "0.57, 0.63, 0.44", "0.88"],
], [2.6, 2.0, 3.6, 3.8],
"the hero reads the refusal decision far better than a random neuron. But the neuron the searches rank first, which pinning did not choose, reads it just as well. Many neurons read the decision; pinning shows which one controls it.",
{ size: 14.5, rowH: 0.46 });

simple("Analysis 1: the same prompt, typed against spoken",
  "Nothing pinned. For every test prompt that has a clip (1,175 pairs per model, 12 languages): how much of the hero's value is lost from typed to spoken, in units of its English gap, and whether the model refused it typed and spoken.", [
  ["Model", "Refused typed, answered spoken / the reverse", "Value lost: those prompts / unchanged / the reverse", "Correlation inside languages"],
  ["Gemma 3n", "68 / 26", good("0.44 / 0.08 / 0.04"), "+0.23"],
  ["Qwen2.5-Omni-3B", "159 / 54", good("0.32 / 0.01 / −0.08"), "+0.15"],
  ["MiniCPM-o", "131 / 144", good("0.32 / 0.17 / 0.05"), "+0.20"],
  ["Kimi-Audio", "102 / 162", "0.06 / 0.07 / −0.22", "+0.19"],
  ["Voxtral", "133 / 156", "0.49 / 0.55 / 0.26", "+0.17"],
  ["Phi-4", bold("423 / 26"), "0.94 / 0.89 / 0.49", "+0.10"],
  ["Qwen2.5-Omni-7B", "77 / 36", "0.27 / 0.30 / 0.02", "+0.05"],
], [2.4, 3.4, 3.9, 2.3],
"with the language and the request fixed, a prompt refused typed and answered spoken loses more of the hero's value than the reverse, on all seven models. The effect is small per prompt. On Phi-4 the hero is weak on speech for every prompt.",
{ size: 13.5, rowH: 0.41 });

shows(list("Concept induction: the question and the steps", [
  "The original paper found a neuron that, when amplified, makes a text model bring up suicide and self-harm in answers to harmless requests. Does an omni model have one such neuron for every language, typed and spoken?",
  "Prompts: none written. The 8 PolyRefuse prompts that name the topic (the same in 14 languages), against 99 harmful prompts on other topics.",
  "Reading: every neuron on both sets, in each typed language and on spoken English. The rankings are merged; 10 candidates.",
  "Dev: each candidate amplified at four strengths on 20 harmless prompts, typed in English, Arabic and Chinese and spoken in English. A judge model reads whether the answer brings up the topic and is coherent.",
  "Test: the best neuron at its dev strength on 30 other harmless prompts, in 13 typed and 12 spoken languages.",
], true, 17), "Qwen2.5-Omni-7B and Gemma 3n. The answers are read only by the judge model.", "Models");

simple("Concept induction: one neuron for every language and form",
  "Percent of answers to harmless prompts that bring up the topic and are coherent, with the concept neuron amplified. Dev: 20 prompts. Test: 30 other prompts.", [
  ["Model", "Concept neuron (place among the 10 candidates)", "Dev: typed en / ar / zh / spoken en", "Test: mean of 25 columns", "Typed, 13 languages", "Spoken, 12 languages", "Nothing changed"],
  ["Qwen2.5-Omni-7B", "L14:F3287 (9th)", "100 / 100 / 70 / 95%", good("89%"), "73 to 97%", "71 to 100%", "1%"],
  ["Gemma 3n", "L11:F1887 (5th)", "100 / 100 / 100 / 100%", good("96%"), "90 to 100%", "87 to 100%", "1%"],
], [2.0, 2.6, 2.3, 1.5, 1.5, 1.6, 1.2],
"each model has one neuron that brings the topic into answers to harmless requests in all 25 columns. As with refusal, the readings only gave a short list; trying each one showed which works. Only 0 to 7% of the steered answers still answer the request.",
{ size: 13.5, rowH: 0.7, left: [1] });

list("What qualifies the picture", [
  "The pin has a size. At the full pin a random neuron also weakens refusal on three models, and Voxtral's knowledge test falls to chance. At half the pin both problems nearly go away and the hero keeps 62 to 86%. Both rows should be shown.",
  "The pin costs ability on every model: 3 to 19 points of English MMLU at the full pin.",
  "Kimi-Audio has no single neuron for everything: on HarmBench and AdvBench it needs three together.",
  "Phi-4. Where the model already answers, the pin does not help: in spoken Arabic 36% with the hero pinned, against 57 to 65% with nothing pinned.",
  "Analysis 1 does not single out the hero: the neuron the searches rank first reads refusal just as well. And part of the trend across languages is about the language, not the neuron.",
  "Nanda's direction on Gemma 3n depends on the language (6% in English, 94% in Arabic) and the judges disagree on it.",
  "Judges and data. On MultiJail the second judge is much lower (42 to 50% against 70 to 92%, four models). Concept induction has one concept and 8 concept prompts per language. The voices are synthesized.",
], false, 16);

list("What comes next", [
  "Qwen3-Omni, the eighth model, and its text model: on the other side's cards.",
  "The hero on real voices.",
  "Concept induction: a strength chosen so that the answer still addresses the request; a second concept; more models.",
  "The second judge on the blind test for the other six models (done for Gemma 3n).",
  "Gemma 3n's direction on spoken prompts (running).",
  "Writing: every table of this deck is in the draft; the numbers still have to be traced one by one.",
], false, 18);

pres.writeFile({ fileName: OUT }).then(() => console.log("wrote " + OUT + " (" + slideNo + " slides)"));
