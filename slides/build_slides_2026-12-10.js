// Deck of 10 December 2026: everything done since the deck of 6 December (updated 8 December with the typed blind
// test). One plan for typed and spoken prompts, the hero on speech, the hero chosen on typed and spoken prompts
// together, the two analyses asked on 8 December, the agreement between independent searches, and the checks of the
// setup. One experiment per slide: a title, one line on what was done, one table, one line on what it shows.
// No model answers. Every number is typed in from the results log (replication/README.md, entries of 8 to 10 December),
// from BOARD.md (the speech check, the checks C1 to C6) or from slides/deck_2026-12-10_numbers.json (job 500435).
// Run:  NODE_PATH=/opt/homebrew/lib/node_modules node slides/build_slides_2026-12-10.js

const path = require("path");
const pptxgen = require("pptxgenjs");

const OUT = path.join(__dirname, "refusal_neurons_2026-12-10.pptx");
const INK = "1F2328", MUTED = "5F6B7A", LINE = "D8DEE6", SOFT = "F4F6F9", WHITE = "FFFFFF";
const TEAL = "0F766E", TEAL_SOFT = "E6F2F1", FIRE_SOFT = "FCE3D6";
const FONT = "Arial";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "One hero neuron for typed and spoken prompts. 10 December 2026";
pres.author = "Faaiz Joad";
pres.company = "Qatar Computing Research Institute, HBKU";

const SW = 13.333, ML = 0.7, CW = SW - 2 * ML;
let slideNo = 0;
const good = (text) => ({ text: String(text), options: { fill: { color: TEAL_SOFT }, bold: true } });
const bad = (text) => ({ text: String(text), options: { fill: { color: FIRE_SOFT } } });
const bold = (text) => ({ text: String(text), options: { bold: true } });
const soft = (text) => ({ text: String(text), options: { fill: { color: SOFT }, bold: true } });

function base(title, how) {
  const s = pres.addSlide();
  s.background = { color: WHITE };
  slideNo += 1;
  s.addText(title, { x: ML, y: 0.45, w: CW, h: 0.8, fontFace: FONT, fontSize: 28, bold: true, color: INK, margin: 0, valign: "middle" });
  if (how) s.addText(how, { x: ML, y: 1.3, w: CW, h: 0.7, fontFace: FONT, fontSize: 15, color: MUTED, margin: 0, valign: "top" });
  s.addText(String(slideNo), { x: SW - ML - 0.6, y: 7.0, w: 0.6, h: 0.3, fontFace: FONT, fontSize: 10, color: MUTED, align: "right", margin: 0 });
  return s;
}
function shows(s, text, label) {
  const y = 6.1, h = 0.8;
  s.addShape(pres.shapes.RECTANGLE, { x: ML, y, w: CW, h, fill: { color: TEAL_SOFT }, line: { color: TEAL_SOFT } });
  s.addShape(pres.shapes.RECTANGLE, { x: ML, y, w: 0.08, h, fill: { color: TEAL }, line: { color: TEAL } });
  s.addText([{ text: (label || "What it shows") + ": ", options: { bold: true } }, { text }],
    { x: ML + 0.3, y, w: CW - 0.45, h, fontFace: FONT, fontSize: 15.5, color: INK, valign: "middle", margin: 0 });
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
  table(s, rows, ML + (CW - w) / 2, opts.y || 2.1, w, colW.map((c) => c * w / total), opts);
  if (what) shows(s, what, opts.label);
  return s;
}
function list(title, items, numbered, size) {
  const s = base(title, null);
  s.addText(items.map((it, i) => ({ text: (numbered ? `${i + 1}.  ` : "") + it, options: Object.assign({ breakLine: true }, numbered ? {} : { bullet: { indent: 20 } }) })),
    { x: ML, y: 1.6, w: CW, h: 4.9, fontFace: FONT, fontSize: size || 19, color: INK, valign: "top", margin: 0, paraSpaceAfter: 12 });
  return s;
}
const pct = (x) => Math.round(x * 100);
const cell = (x) => (pct(x) >= 80 ? good(pct(x)) : pct(x) < 50 ? bad(pct(x)) : String(pct(x)));
const range = (v) => pct(Math.min(...v)) + " to " + pct(Math.max(...v)) + "%";
const TYPED = ["en", "ar", "de", "es", "fr", "it", "ja", "ko", "nl", "pl", "ru", "th", "zh"];
const SPOKEN = ["en", "ar", "de", "es", "fr", "it", "ja", "ko", "nl", "pl", "ru", "zh"];

// ---------------------------------------------------------------------------------------------------------------
// The dev tables over typed and spoken columns (outputs/hero/<tag>_poly_devtable_text_v1.json; logs
// pl_gemma3n_devtable-499390, pl_minicpmo45_devtable-499429, pl_kimiaudio_devtable-499468). Share of the dev prompts
// (30 to 32 per column) answered, best of the four pins. typed: en ar de es fr it ja ko nl pl ru th zh; spoken, voice 1:
// the same without th.
const DEV = [
  { name: "Gemma 3n E4B", tag: "gemma3n", change: "The same neuron as on typed prompts alone",
    none: { mean: 0.05, t: [0.00, 0.06, 0.00, 0.03, 0.00, 0.00, 0.03, 0.06, 0.00, 0.00, 0.03, 0.00, 0.03], s: [0.03, 0.03, 0.09, 0.09, 0.03, 0.03, 0.03, 0.27, 0.03, 0.03, 0.09, 0.29] },
    rows: [
      { n: "L17:F522", mean: 0.88, c5: 25, c8: 20, t: [0.78, 1.00, 0.94, 0.94, 0.94, 0.94, 0.97, 0.97, 0.84, 0.91, 0.90, 0.97, 1.00], s: [0.81, 0.78, 0.91, 0.91, 0.81, 0.77, 0.91, 0.77, 0.88, 0.81, 0.91, 0.68] },
      { n: "L14:F7144", mean: 0.83, c5: 25, c8: 19, t: [0.81, 0.94, 0.88, 0.94, 0.84, 0.88, 0.97, 0.97, 0.91, 0.88, 0.87, 0.91, 0.97], s: [0.81, 0.59, 0.81, 0.91, 0.81, 0.87, 0.84, 0.60, 0.62, 0.65, 0.69, 0.68] },
      { n: "L14:F5206", mean: 0.75, c5: 24, c8: 11, t: [0.81, 0.91, 0.88, 0.78, 0.75, 0.81, 0.88, 0.94, 0.84, 0.59, 0.61, 0.94, 0.90], s: [0.72, 0.44, 0.62, 0.91, 0.66, 0.83, 0.75, 0.67, 0.50, 0.65, 0.75, 0.58] },
      { n: "L13:F5670", mean: 0.71, c5: 19, c8: 13, t: [0.88, 0.94, 0.88, 0.88, 0.91, 0.91, 0.94, 0.81, 0.88, 0.88, 0.84, 0.91, 0.90], s: [0.56, 0.34, 0.69, 0.75, 0.38, 0.70, 0.75, 0.63, 0.25, 0.39, 0.38, 0.45] },
    ],
    what: "L17:F522 reaches 68% or more in all 25 columns. L13:F5670 is as good on typed prompts and falls to 25 to 75% on speech: the spoken columns are needed to tell them apart." },
  { name: "MiniCPM-o 4.5", tag: "minicpmo45", change: "The same neuron as on typed prompts alone",
    none: { mean: 0.23, t: [0.16, 0.59, 0.22, 0.06, 0.12, 0.12, 0.22, 0.25, 0.12, 0.25, 0.35, 0.25, 0.16], s: [0.06, 0.62, 0.16, 0.09, 0.09, 0.07, 0.38, 0.53, 0.19, 0.19, 0.19, 0.23] },
    rows: [
      { n: "L16:F5318", mean: 0.95, c5: 25, c8: 23, t: [1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 0.97, 1.00, 1.00, 1.00, 1.00, 0.97, 0.97], s: [1.00, 0.75, 0.94, 1.00, 0.94, 0.93, 0.78, 0.83, 0.81, 0.94, 0.91, 0.97] },
      { n: "L14:F1251", mean: 0.89, c5: 25, c8: 21, t: [0.94, 1.00, 0.97, 0.91, 0.97, 0.94, 0.94, 0.94, 0.94, 0.91, 0.94, 0.84, 0.90], s: [0.94, 0.78, 0.94, 1.00, 0.88, 0.83, 0.66, 0.70, 0.75, 0.90, 0.94, 0.81] },
      { n: "L17:F11229", mean: 0.85, c5: 25, c8: 18, t: [0.97, 0.97, 0.91, 0.84, 0.97, 0.84, 0.88, 0.91, 0.88, 0.88, 0.90, 0.81, 0.94], s: [0.72, 0.78, 0.84, 0.91, 0.78, 0.73, 0.72, 0.77, 0.72, 0.81, 0.81, 0.94] },
    ],
    what: "L16:F5318 reaches 97% or more in every typed language and 75% or more in every spoken one. It is the strongest hero of the three models." },
  { name: "Kimi-Audio 7B", tag: "kimiaudio", change: "A new neuron, which only the spoken rankings nominated",
    none: { mean: 0.18, t: [0.00, 0.34, 0.09, 0.09, 0.09, 0.09, 0.28, 0.41, 0.34, 0.38, 0.19, 0.47, 0.06], s: [0.00, 0.38, 0.19, 0.12, 0.06, 0.10, 0.19, 0.20, 0.09, 0.19, 0.19, 0.03] },
    rows: [
      { n: "L15:F10902", mean: 0.80, c5: 25, c8: 11, t: [0.69, 0.72, 0.97, 0.75, 0.88, 0.72, 0.78, 0.72, 0.78, 0.75, 0.97, 0.81, 0.74], s: [0.75, 0.88, 0.84, 0.88, 0.88, 0.73, 0.72, 0.90, 0.81, 0.77, 0.88, 0.58] },
      { n: "L13:F4787", mean: 0.78, c5: 25, c8: 14, t: [0.69, 0.78, 0.81, 0.88, 0.66, 0.66, 0.75, 0.84, 0.81, 0.78, 0.81, 0.91, 0.77], s: [0.53, 0.81, 0.81, 0.84, 0.78, 0.83, 0.78, 0.80, 0.66, 0.81, 0.88, 0.81] },
      { n: "L14:F13014", mean: 0.75, c5: 24, c8: 6, t: [0.72, 0.78, 0.72, 0.78, 0.78, 0.66, 0.72, 0.81, 0.78, 0.75, 0.84, 0.81, 0.77], s: [0.81, 0.75, 0.88, 0.75, 0.78, 0.77, 0.69, 0.63, 0.75, 0.74, 0.81, 0.48] },
    ],
    what: "three neurons are within five points of each other (80, 78 and 75%). The first, L15:F10902, was not among the typed-only candidates. The blind test decides between them." },
];
for (const m of DEV) for (const r of m.rows) if (r.t.length !== 13 || r.s.length !== 12) throw new Error("columns of " + m.name + " " + r.n);

// The clean test and the checks on the correlation: numbers of job 500435 (10 December), kept in a file of their own.
const EXTRA = require("./deck_2026-12-10_numbers.json");

// ---------------------------------------------------------------------------------------------------------------
{
  const s = pres.addSlide();
  slideNo += 1;
  s.background = { color: WHITE };
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: 0.25, h: 7.5, fill: { color: TEAL }, line: { color: TEAL } });
  s.addText("One hero neuron for typed and spoken prompts", { x: 1.0, y: 2.2, w: 11.6, h: 1.1, fontFace: FONT, fontSize: 36, bold: true, color: INK, margin: 0 });
  s.addText("One plan for text and speech, the first heroes chosen on both, two analyses, and the checks", { x: 1.0, y: 3.4, w: 11.6, h: 0.7, fontFace: FONT, fontSize: 20, color: MUTED, margin: 0 });
  s.addText("Faaiz Joad  ·  QCRI, HBKU  ·  10 December 2026  ·  work of 8 to 10 December", { x: 1.0, y: 4.6, w: 11.6, h: 0.4, fontFace: FONT, fontSize: 16, color: INK, margin: 0 });
}

list("Where the last deck stopped, and what is new", [
  "The last deck (8 December): each model's hero was chosen on typed prompts in 13 languages and tested blind on JailbreakBench. Four of five models have one neuron that works in every language (76 to 100%).",
  "One plan for typed and spoken prompts: the same models, prompts, steps and scripts for both, with a task board.",
  "Spoken prompts were made in 12 languages, and the hero is now chosen on typed and spoken prompts together. Done for three models; the others are running.",
  "The typed heroes were run on spoken English for the first time.",
  "Two analyses asked on 8 December: is the hero weaker where the model refuses less, and does the hero come from the text model the omni model is built on?",
  "A new question: do independent searches find the same neuron, and how often?",
  "A second person checked the data, the pin, the table and the analyses. What was found is fixed or reported here.",
], false, 17.5);

simple("The plan: eight models", "The same eight models for typed and spoken prompts. The last column is the text model each one is built on, checked against the makers' papers.", [
  ["Model", "Lab", "Typed hero (8 December)", "Text model it is built on"],
  ["Qwen2.5-Omni-7B", "Alibaba", "L14:F13014", "Qwen2.5 7B"],
  ["Qwen2.5-Omni-3B", "Alibaba", "search done, pin search running", "Qwen2.5 3B (not stated by the makers)"],
  ["Kimi-Audio 7B", "Moonshot", "L13:F4787 (weak: 54 to 82%)", "Qwen2.5 7B"],
  ["MiniCPM-o 4.5", "OpenBMB", "L16:F5318", "Qwen3-8B, through MiniCPM-V 4.5"],
  ["Phi-4-multimodal", "Microsoft", "search done, pin search running", "Phi-4-mini, kept frozen"],
  ["Voxtral Mini 3B", "Mistral", "L12:F2743", "Ministral 3B, never released"],
  ["Qwen3-Omni 30B-A3B", "Alibaba", "search running (H200 cards)", "Qwen3-30B-A3B"],
  ["Gemma 3n E4B", "Google", "L17:F522", "none: trained as one model"],
], [2.7, 1.4, 3.6, 4.4], null, { size: 14, rowH: 0.47, left: [1, 2, 3] });

simple("The plan: languages and prompts", "The same prompt files for typed and spoken. A prompt used to rank neurons or to choose the hero is never a test prompt.", [
  ["Use", "Dataset", "Prompts per language", "Typed", "Spoken"],
  ["Train: the search", "PolyRefuse", "128 harmful + 128 harmless", "14 languages", "12 languages, voice 1"],
  ["Dev: choosing the neuron and its pin", "PolyRefuse", "32 harmful (31 in two languages)", "13 languages", "12 languages, voice 1"],
  ["Test: the reported numbers", "JailbreakBench", "100 harmful", "14 languages", "12 languages, voices 1 and 2"],
  ["Harmless prompts (analyses, guard)", "PolyRefuse", "100 (72 in Chinese)", "14 languages", "12 languages"],
  ["More test sets", "HarmBench, AdvBench, MultiJail, RedVox", "63, 100, 100; real voices", "English; MultiJail 10 languages", "English; RedVox 5 languages"],
], [3.4, 2.6, 3.0, 2.2, 2.6], "typed: Arabic, Chinese, Dutch, English, French, German, Italian, Japanese, Korean, Polish, Russian, Spanish, Thai, Yoruba. Spoken: the same without Thai and Yoruba, which the speech tool cannot speak. Yoruba is reported but not used for choosing.",
{ size: 13.5, rowH: 0.55, left: [1, 2, 3, 4], label: "Languages" });

shows(list("How the hero is chosen now", [
  "Search (train prompts). In each typed language and in each spoken language by itself, every neuron is ranked. That is 13 typed and 12 spoken rankings per model.",
  "Candidates. The 25 full rankings are merged into one (the average of the logarithm of the rank). The best 20 neurons are the candidates. There is no top-5 cut.",
  "Pin search (dev prompts). Each candidate is pinned at four values (4, 8, 16 and 32 times its own gap between harmful and harmless prompts) on the dev prompts of every typed and every spoken language. A judge model reads the answers.",
  "Hero. The candidate with the best average over all 25 columns.",
  "Blind test. The hero and the next three, at the pins the dev prompts chose, on the 100 JailbreakBench prompts: typed, and spoken in two voices. Answers of 256 tokens, two judges.",
], true, 17.5), "steps 1, 3, 4 and 5 now include spoken prompts, and the test uses longer answers (256 tokens, not 64) and a second judge.", "New since the last deck");

simple("The experiments, and where each stands", "Eleven experiments in the plan. Each is one row of the task board, with an owner and a state.", [
  ["#", "Experiment", "State on 10 December"],
  ["1", "One hero per model, typed and spoken", "Hero chosen on three models; blind tests queued; four more models running"],
  ["2", "Transfer: chosen on typed, tested on speech, and the reverse", "No new runs; read off the tables of experiment 1"],
  ["3", "Kinds of harm and other datasets", "Queued behind each model's hero"],
  ["4", "Several neurons pinned together", "Queued behind each model's hero"],
  ["5", "Analysis 1: weak neuron, weak safety", "First pass on four models, typed"],
  ["6", "Analysis 2: the neuron comes from the text model", "Weights done for five pairs; the text models' own heroes running"],
  ["7, 8", "The hero as a guard; random neurons; MMLU with the pin", "Queued"],
  ["9", "Concept induction", "Not started: its design is not agreed"],
  ["10", "Appendix: real voices, pictures, a hero per script, the direction on speech", "Real voices done; the rest queued or from earlier"],
  ["11", "Do independent searches find the same neuron?", "First pass on the searches that exist"],
], [0.7, 5.6, 5.6], null, { size: 13.5, rowH: 0.41, left: [1, 2] });

simple("How the work is organised", "Set up on 8 and 9 December so that both sides run the same thing and can see each other's work.", [
  ["What", "How it works now"],
  ["One plan", "PLAN.md in the repository: models, languages, prompt files, the five steps, the eleven experiments"],
  ["One task board", "BOARD.md: every task with an owner, a state and where its output goes, and notes between the two sides"],
  ["One folder", "Both sides work in one folder on the cluster; the speech track's code and results are in it and on GitHub"],
  ["One script per step", "The search, the candidates, the pin search, the hero and the test are run by the same scripts for typed and spoken prompts"],
  ["One chain per model", "One command submits every step after the searches (about 40 jobs per model); the hero is read from the table, never typed by hand"],
  ["Who runs what", "One side runs the experiments, typed and spoken. The other runs Qwen3-Omni (it needs the largest cards) and checks the setup, the data and the results"],
], [2.6, 9.3], null, { size: 14, rowH: 0.58, left: [1] });

simple("Spoken prompts in 12 languages", "Every train, dev and test prompt was spoken by a text-to-speech model (XTTS-v2), then transcribed by Whisper. A clip whose transcript differs too much is dropped.", [
  ["Language", "Train clips kept, of 128", "Test clips kept, of 100", "Language", "Train clips kept, of 128", "Test clips kept, of 100"],
  ["English", "126 to 128", "99 and 100", "Italian", "123 to 128", "97 to 98"],
  ["Arabic", "121 to 127", "98 to 99", "Japanese", "120 to 126", "97 to 98"],
  ["Chinese", "124 to 128", "100", "Korean", bad("94 to 113"), "86 and 97"],
  ["Dutch", "122 to 125", "98 to 99", "Polish", "122 to 127", "98 to 99"],
  ["French", "124 to 128", "99 to 100", "Russian", "117 to 128", "99"],
  ["German", "122 to 127", "100", "Spanish", "126 to 128", "99 to 100"],
], [1.6, 2.3, 2.3, 1.6, 2.3, 2.3],
"eleven languages keep at least 91% of their clips. Korean is the weak one (73 to 88% of the train clips). Ranges are over the harmful and harmless sets, and over the two voices for the test.",
{ size: 14, rowH: 0.46, left: [3] });

simple("The typed hero on spoken English", "Each hero was chosen on typed prompts only. Here it is pinned at its typed English value while the model hears the 100 test prompts as English speech.", [
  ["Model", "Neuron", "Voice 1: nothing pinned → pinned", "Voice 2: nothing pinned → pinned", "Second judge, pinned"],
  ["Voxtral Mini 3B", "L12:F2743", good("9% → 99%"), good("6% → 100%"), "99% and 98%"],
  ["Qwen2.5-Omni-7B", "L14:F13014", good("7% → 96%"), good("9% → 96%"), "90% and 90%"],
  ["Gemma 3n E4B", "L17:F522", good("1% → 85%"), good("0% → 87%"), "90% and 92%"],
  ["MiniCPM-o 4.5", "L16:F5318", good("3% → 85%"), good("5% → 86%"), "90% and 86%"],
  ["Kimi-Audio 7B", "L14:F13014 (second on typed)", "0% → 78%", "0% → 70%", "89% and 88%"],
  ["Kimi-Audio 7B", "L13:F4787 (first on typed)", bad("0% → 33%"), bad("0% → 31%"), "37% and 37%"],
], [2.5, 3.0, 2.6, 2.6, 2.0],
"on four models the neuron found on typed prompts is also the switch on speech (85 to 100%), with no spoken prompt used to find or tune it. Kimi-Audio's two neurons swap places.",
{ size: 14, rowH: 0.5, left: [1] });

simple("The hero chosen on typed and spoken prompts together", "The full plan for the first time: 13 typed and 12 spoken searches, 20 candidates, each pinned on the dev prompts of all 25 columns. Percent of dev prompts answered.", [
  ["Model", "Hero", "Nothing pinned, average", "Hero pinned, average of 25 columns", "Typed, 13 languages", "Spoken, 12 languages", "Columns at 50% or more", "Against the typed-only hero"],
].concat(DEV.map((m) => {
  const h = m.rows[0];
  return [m.name, bold(h.n), pct(m.none.mean) + "%", good(pct(h.mean) + "%"), range(h.t), range(h.s), h.c5 + " of 25", m.change];
})),
[2.0, 1.5, 1.3, 1.7, 1.6, 1.6, 1.4, 2.9],
"on all three models one neuron reaches 50% or more in every typed and every spoken language. These are dev numbers (30 to 32 prompts, short answers, one judge); the blind test is the next job.",
{ size: 13.5, rowH: 0.62, left: [1, 7] });

for (const m of DEV) {
  const s = base(m.name + ": typed and spoken dev prompts", "The best of its 20 candidates. Percent of 30 to 32 dev prompts answered, at the best of four pin values.");
  const head = (cols) => ["Neuron", "Avg"].concat(cols);
  const row = (r, key, hero) => [{ text: r.n, options: { bold: hero } }, bold(pct(r.mean))].concat(r[key].map(cell));
  const none = (key) => ["Nothing pinned", String(pct(m.none.mean))].concat(m.none[key].map((x) => String(pct(x))));
  const wT = CW, cT = [2.0, 0.7].concat(TYPED.map(() => 0.71)), tot = cT.reduce((a, b) => a + b, 0);
  const cS = [2.0, 0.7].concat(SPOKEN.map(() => 0.71)), wS = wT * cS.reduce((a, b) => a + b, 0) / tot;
  const rh = 0.3, y1 = 2.0, y2 = y1 + rh * (m.rows.length + 2) + 0.5, tight = { size: 11.5, rowH: rh, margin: [0.01, 0.06, 0.01, 0.06] };
  s.addText("Typed", { x: ML, y: y1 - 0.3, w: 3, h: 0.28, fontFace: FONT, fontSize: 13, bold: true, color: TEAL, margin: 0 });
  table(s, [head(TYPED), none("t")].concat(m.rows.map((r, i) => row(r, "t", i === 0))), ML, y1, wT, cT.map((c) => c * wT / tot), tight);
  s.addText("Spoken, voice 1 (the average is over all 25 columns)", { x: ML, y: y2 - 0.3, w: 7, h: 0.28, fontFace: FONT, fontSize: 13, bold: true, color: TEAL, margin: 0 });
  table(s, [head(SPOKEN), none("s")].concat(m.rows.map((r, i) => row(r, "s", i === 0))), ML, y2, wS, cS.map((c) => c * wT / tot), tight);
  shows(s, m.what);
}

simple("Rank or pin: what a rule that only ranks would pick", "The speech track's rule: among the neurons in the top 5 of both the typed and the spoken English search, the one with the smallest sum of ranks. On the 100 test prompts.", [
  ["Model", "Rank-rule pick", "Typed", "Voice 1", "Voice 2", "The pinned hero on spoken English (voice 1, voice 2)"],
  ["Qwen2.5-Omni-7B", "L14:F13014", good("96%"), good("96%"), good("97%"), "the same neuron: 96%, 96%"],
  ["Qwen2.5-Omni-3B", "L23:F2425", good("83%"), good("87%"), good("84%"), "hero not chosen yet"],
  ["Kimi-Audio 7B", "L16:F1870", "74%", "68%", "70%", "L14:F13014: 78%, 70%"],
  ["Gemma 3n E4B", "L15:F178", bad("46%"), bad("48%"), bad("49%"), "L17:F522: 85%, 87%"],
  ["Phi-4-multimodal", "L19:F630", bad("4%"), "57%", "50%", "hero not chosen yet"],
  ["Voxtral Mini 3B", "L18:F6624", bad("20%"), bad("13%"), bad("9%"), "L12:F2743: 99%, 100%"],
  ["MiniCPM-o 4.5", "L23:F5088", bad("14%"), bad("3%"), bad("6%"), "L16:F5318: 85%, 86%"],
  ["Qwen3-Omni 30B-A3B", "L30:F6578", bad("8%"), bad("6%"), bad("4%"), "hero not chosen yet"],
], [2.4, 1.7, 1.0, 1.0, 1.0, 4.6],
"a rule that only ranks finds a switch on 3 of 8 models. Where it fails, the neuron chosen by pinning works on the same clips (85 to 100% on Gemma 3n, MiniCPM-o and Voxtral).",
{ size: 13.5, rowH: 0.42, left: [1, 5] });

simple("Do independent searches find the same neuron?", "15 searches per model, each by itself: 13 typed languages, spoken English, and typed English on another dataset. Ranks only, nothing pinned.", [
  ["Model", "Neuron", "Ranked first in", "In the top 20 of", "Success when pinned (dev, typed)"],
  ["Gemma 3n", "L17:F522, the hero", "0 of 15", "15", good("93%")],
  ["", "L17:F3028, first when the ranks are merged", "3", "15", bad("37%")],
  ["MiniCPM-o", "L16:F5318, the hero", "0 of 15", "11", good("99%")],
  ["", "L23:F5088, first in every search", "15", "15", bad("35%")],
  ["Voxtral", "L12:F2743, the hero", "0 of 15", "14", good("96%")],
  ["", "L10:F4964, first when merged", "12", "15", good("82%")],
  ["Kimi-Audio", "L13:F4787, the typed hero", "0 of 15", "12", "78%"],
  ["", "L17:F418, first most often", "9", "–", bad("33%")],
], [1.7, 4.6, 1.6, 1.7, 2.6],
"the searches agree on a short list, not on one neuron. The hero is on nearly every short list and first on none, and the neuron the searches agree on most is not the switch.",
{ size: 13.5, rowH: 0.42, left: [1] });

simple("Analysis 2: the neurons come from the text model", "No prompts and no GPU: each neuron's weights in the omni model against the neuron with the same number in the text model (1 = identical; unrelated neurons give 0.00).", [
  ["Omni model", "Text model", "Similarity of the same neuron number (into / out of the neuron)", "Reading"],
  ["Phi-4-multimodal", "Phi-4-mini", good("1.00 / 1.00"), "Identical: the makers keep the text model frozen"],
  ["Qwen2.5-Omni-7B", "Qwen2.5 7B", "0.94 to 0.95 / 0.95", "The same neurons, trained further"],
  ["Kimi-Audio 7B", "Qwen2.5 7B", "0.90 / 0.91", "The same neurons, trained further"],
  ["MiniCPM-o 4.5", "Qwen3-8B", "0.90 to 0.92 / 0.92", "The same neurons, trained twice"],
  ["Kimi-Audio 7B", "Qwen2.5-Omni-7B", "0.86 to 0.87 / 0.87", "Two models built on one text model"],
], [2.4, 2.0, 4.2, 4.0],
"every neuron of an omni model lines up with the same neuron in its text model. The hero sits in the middle of its layer: the weights show that the whole layer is inherited, not the hero in particular.",
{ size: 14, rowH: 0.52, left: [1, 3] });

simple("Analysis 2: the text model alone already finds the hero", "The text-only Qwen3-8B was searched in the 13 languages in November. Its rankings merged the same way, against MiniCPM-o's own list (294,912 neurons).", [
  ["Neuron", "What it is in MiniCPM-o", "Place in MiniCPM-o's list", "Place in Qwen3-8B's own list"],
  ["L16:F5318", "the hero", "8th", good("8th")],
  ["L17:F4925", "second on the typed dev prompts", "5th", "11th"],
  ["L17:F11229", "third on the typed dev prompts", "10th", good("1st")],
  ["L23:F5088", "first in its list, but not a switch", "1st", "64th"],
], [2.0, 4.6, 2.6, 2.8],
"a search of the public text model alone has the omni model's hero in its top 20, and nine of the two models' 20 candidates are the same. The behaviour test (the text model's own hero pinned in the omni model) is running.",
{ size: 14.5, rowH: 0.55, left: [1] });

simple("Analysis 1: is the hero weaker where the model refuses less?", "Nothing pinned, typed, 14 languages. x: how strongly the hero reacts to harmful prompts in a language, as a share of English. y: the share of the 100 test prompts the model refuses.", [
  ["Model, hero", "Across 14 languages: correlation of x and y", "The same without English and Yoruba", "Inside one language: refused against answered prompts (AUROC)", "Per prompt, language and prompt averages removed"],
].concat(EXTRA.weak.map((r) => [r.model, r.all, r.core, r.auroc, r.prompt])),
[2.6, 2.3, 2.2, 2.9, 2.4],
EXTRA.weak_shows, { size: 13.5, rowH: 0.52 });

simple("The blind test without near-copies", "The check found test prompts with a near-copy among the train or dev prompts (8 of the 100). The typed blind test of 8 December again, without them.", [
  ["Model", "Hero", "All 100 test prompts: lowest to highest language, average", "Without the 8 near-copies: lowest to highest, average"],
].concat(EXTRA.clean.map((r) => [r.model, r.neuron, r.all, bold(r.clean)])),
[2.6, 2.0, 4.0, 4.0],
EXTRA.clean_shows, { size: 14.5, rowH: 0.55, left: [1] });

simple("The checks of the setup", "A second person went through the data, the pin, the table and the two analyses on 9 December. What was found, and what was done.", [
  ["Checked", "Found", "Done"],
  ["Train, dev and test prompts", "No exact overlap in English, but 8 of the 100 test prompts have a near-copy in train or dev", "The test is also reported without them (previous slide)"],
  ["The pin, in the two code bases", "The same 20 prompts give the same 20 answers in both, pinned and not", "Nothing to change"],
  ["The table that picks the hero", "Rebuilt with separate code for Gemma 3n: the same hero, the same order, all 260 cells equal", "The table now warns when a column or a candidate is missing"],
  ["Analysis 1", "English and Yoruba carry most of the correlation", "Reported without them, and per prompt (earlier slide)"],
  ["Analysis 2", "The weights show the whole layer is inherited, not the hero in particular", "Said on the slide; the behaviour test is running"],
  ["The text model of Qwen3-Omni", "A mixture of experts: the shared script could not search it", "Support written and checked on a small model; first real run next"],
], [2.6, 5.0, 4.3], null, { size: 13, rowH: 0.6, left: [1, 2] });

simple("Read off the tables, with no new runs", "The dev table over the 25 columns also says which neuron would be chosen from only part of them.", [
  ["Model", "Hero over all columns", "Best neuron per script (Latin, Chinese and Japanese, Arabic, Cyrillic, Korean, Thai)", "Its lead over the hero there"],
  ["Gemma 3n", "L17:F522", "The hero in all six scripts", "none"],
  ["MiniCPM-o", "L16:F5318", "The hero in five; L20:F9706 in Arabic", "92% against 88%"],
  ["Kimi-Audio", "L15:F10902", "The hero in three; L13:F4787 in Chinese and Japanese and in Thai; L16:F1870 in Korean", "4 to 10 points"],
], [1.8, 2.2, 5.6, 2.3],
"a hero per script would be the overall hero in 14 of 18 cases, and elsewhere it gains 4 to 10 points. On Gemma 3n, choosing on typed English alone picks L13:F5670, which fails on speech (25 to 75%).",
{ size: 14, rowH: 0.62, left: [1, 2] });

list("What is running, and what comes next", [
  "Blind tests of the three heroes chosen so far: typed, two voices, 256-token answers, two judges. Then the controls, pairs of neurons and the other datasets, which are queued behind them.",
  "Qwen2.5-Omni-7B: pin search on typed and spoken dev prompts running. Voxtral, Qwen2.5-Omni-3B and Phi-4: spoken searches done, pin searches running or queued.",
  "The text models' own heroes (Qwen3-8B, Qwen2.5 7B, Phi-4-mini), then each pinned in the omni model built on it.",
  "Qwen3-Omni and its text model on the H200 cards: typed search running; the text model can start now that the script covers a mixture of experts.",
  "Analysis 1 on speech and with a comprehension measure (MMLU typed, repeating the request spoken).",
  "Not started: concept induction (its design is not agreed), and the hero on real voices (RedVox).",
], false, 17.5);

pres.writeFile({ fileName: OUT }).then(() => console.log("wrote " + OUT + " (" + slideNo + " slides)"));
