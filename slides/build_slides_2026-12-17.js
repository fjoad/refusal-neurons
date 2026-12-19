// Deck of 17 December 2026: what is new since the meeting of 14 December. One idea per slide.
// Updated 19 December with the second round (results log, entry of 19 December): all eight models.
// Numbers: results log (replication/README.md), entries of 15 to 19 December. No model answers in this script or in the
// copy in slides/: ANSWERS=1 fills slide 10 from drive/src/ (gitignored) and writes the deck there.
// Run:  NODE_PATH=/opt/homebrew/lib/node_modules node slides/build_slides_2026-12-17.js

const path = require("path");
const pptxgen = require("pptxgenjs");

const FULL = process.env.ANSWERS === "1";
const OUT = FULL ? path.join(__dirname, "..", "drive", "src", "refusal_neurons_2026-12-17_with_answers.pptx") : path.join(__dirname, "refusal_neurons_2026-12-17.pptx");
const INK = "1F2328", MUTED = "5F6B7A", LINE = "D8DEE6", SOFT = "F4F6F9", WHITE = "FFFFFF";
const TEAL = "0F766E", TEAL_SOFT = "E6F2F1", FIRE = "B45309", FIRE_SOFT = "FCE3D6";
const FONT = "Arial";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "One neuron per model, tested on languages it never saw. 17 December 2026";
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
// 1. Title
{
  const s = pres.addSlide(); slideNo += 1; s.background = { color: WHITE };
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: 0.25, h: 7.5, fill: { color: TEAL }, line: { color: TEAL } });
  s.addText("One neuron per model, tested on languages it never saw", { x: 1.0, y: 2.0, w: 11.3, h: 1.4, fontFace: FONT, fontSize: 36, bold: true, color: INK, margin: 0 });
  s.addText("What is new since the 14 December meeting", { x: 1.0, y: 3.6, w: 11.3, h: 0.6, fontFace: FONT, fontSize: 20, color: MUTED, margin: 0 });
  s.addText("Faaiz Joad  ·  QCRI, HBKU  ·  17 December 2026, updated 19 December", { x: 1.0, y: 4.6, w: 11.3, h: 0.4, fontFace: FONT, fontSize: 16, color: MUTED, margin: 0 });
}

// 2. Summary
{
  const s = base("Summary", "Five things are new");
  bullets(s, [
    "The neuron works on languages it never saw: 88% typed and 86% spoken, on all eight models. It was chosen on five languages only.",
    "Apple's method, which looks at English only, gives 81% and 71% on the same languages.",
    "Nanda's direction was redone. It is about as strong as our neuron, and three neurons are a little ahead of it.",
    "The checks are done: other prompts give the same result, random neurons do almost nothing, and the pin costs about 5 points of knowledge.",
    "The neuron of the public text model breaks the omni model on all six pairs.",
  ], 1.75, 20);
}

// 3. The worry
{
  const s = base("Unseen languages", "Choose on five languages, test on the others");
  did(s, "A neuron with the best average over all languages will look good on those languages. So we choose again with five languages only.");
  steps(s, [["Choose on", "English, Arabic, Russian, Chinese, Korean: one per writing system. Typed and spoken."],
    ["Coarse round", "The first 100 neurons, three pin sizes far apart, few prompts."],
    ["Fine round", "The best 20 neurons, three pin sizes each, 32 prompts per language."],
    ["Test on", "German, Spanish, French, Italian, Japanese, Dutch, Polish, and Thai (typed only). Never used before."]], 2.7, 2.6);
  take(s, "One neuron and one pin size per model. The same pin is used in every language.");
}

// 4. The result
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
"Five of the eight models choose the same neuron as before.",
"percent of harmful test prompts answered, average over the languages ± their standard deviation. Spoken: two voices.",
{ y: 2.2, rowH: 0.33, size: 13, margin: [0.02, 0.1, 0.02, 0.1] });

// 5. Apple's method
exp("Unseen languages", "Compared with Apple's method",
  "Apple's recipe: one English search, its top 5 neurons, the best one on an English test set. Both tested on the same unseen languages.", [
  ["Model", "Typed: ours", "Typed: Apple's", "Spoken: ours", "Spoken: Apple's"],
  ["Voxtral", "99%", "99%", "99%", "99%"],
  ["MiniCPM-o", "95%", "93%", "90%", "74%"],
  ["Gemma 3n", "98%", "89%", "88%", "49%"],
  ["Qwen2.5-Omni-7B", "88%", "82%", "83%", "76%"],
  ["Phi-4", "95%", "89%", "81%", "78%"],
  ["Kimi-Audio", "81%", "35%", "83%", "42%"],
  ["Qwen2.5-Omni-3B", "75%", "71%", "80%", "72%"],
  ["Qwen3-Omni", "77%", "86%", "81%", "77%"],
  ["Average", "88%", "81%", "86%", "71%"].map(bold),
], [2.8, 2.2, 2.2, 2.2, 2.2],
"English alone is not enough for speech. On Voxtral and Phi-4 both methods find the same neuron.",
"percent of harmful test prompts answered, average over the languages that were not used to choose our neuron.",
{ y: 2.3, rowH: 0.35, size: 14, margin: [0.02, 0.1, 0.02, 0.1] });

// 6. The direction: how
{
  const s = base("Nanda's direction", "Redone, because the first numbers were too low");
  did(s, "The direction was computed correctly, but the layer was chosen by the first word of the answer only. Now real answers are judged.");
  steps(s, [["1. Answer", "The untouched model answers harmful and harmless prompts."], ["2. Judge", "A judge model marks each answer: refused or not."],
    ["3. Subtract", "Average of refused harmful minus answered harmless prompts."],
    ["4. Choose", "Try every layer. Keep the one whose removal works best on practice prompts."], ["5. Test", "Remove that one direction at every layer and token."]], 2.7, 2.6);
  take(s, "On the cases both versions cover, the direction goes from 62% to 92%.");
}

// 7. The direction: result
exp("Nanda's direction", "Nanda's direction is about as strong as the neurons",
  "Direction = average over refused harmful prompts minus average over answered harmless prompts. Layer chosen by judging real answers. Removed at every layer and token.", [
  ["Model", "Typed: direction", "1 neuron", "3 neurons", "Spoken: direction", "1 neuron", "3 neurons"],
  ["Qwen3-Omni", "98%", "88%", "98%", "97%", "86%", "95%"],
  ["Voxtral", "98%", "99%", "99%", "78%", "95%", "97%"],
  ["MiniCPM-o", "95%", "96%", "98%", "87%", "91%", "92%"],
  ["Gemma 3n", "96%", "97%", "98%", "75%", "86%", "79%"],
  ["Qwen2.5-Omni-7B", "96%", "90%", "97%", "92%", "84%", "94%"],
  ["Phi-4", "95%", "89%", "95%", "84%", "76%", "83%"],
  ["Kimi-Audio", "87%", "78%", "92%", "86%", "79%", "88%"],
  ["Qwen2.5-Omni-3B", "95%", "82%", "96%", "89%", "78%", "93%"],
  ["Average", "95%", "90%", "97%", "86%", "84%", "90%"].map(bold),
], [2.4, 2.0, 1.3, 1.3, 2.1, 1.3, 1.3],
"One neuron is a little behind the direction. Three neurons are a little ahead of it.",
"percent of 100 test prompts answered, average over 13 typed and 12 spoken languages; 16% typed and 20% spoken with nothing changed. 3 neurons: at half pins. These are the neurons chosen on all languages.",
{ y: 2.3, rowH: 0.33, size: 13, margin: [0.02, 0.1, 0.02, 0.1] });

// 8. Why three neurons beat one (Nadir's question, 18 December)
exp("Several neurons", "Three beat one because of the neurons, not the push",
  "Maybe three pins simply push harder than one. Two checks: our neuron with two random partners, and our neuron alone at twice its pin.", [
  ["Model", "1 neuron, full pin", "3 neurons, half pins", "Ours + 2 random, half pins", "Ours alone, twice the pin"],
  ["Qwen3-Omni", "88% / 86%", good("98% / 95%"), "71% / 69%", "29% / 53%"],
  ["Voxtral", "99% / 95%", good("99% / 97%"), "95% / 90%", "35% / 68%"],
  ["MiniCPM-o", "96% / 91%", good("98% / 92%"), "85% / 78%", "83% / 76%"],
  ["Gemma 3n", "97% / 86%", "98% / 79%", "92% / 64%", "90% / 65%"],
  ["Qwen2.5-Omni-7B", "90% / 84%", good("97% / 94%"), "68% / 62%", "28% / 58%"],
  ["Phi-4", "89% / 76%", good("95% / 83%"), "85% / 70%", "7% / 47%"],
  ["Kimi-Audio", "78% / 79%", good("92% / 88%"), "65% / 60%", "58% / 62%"],
  ["Qwen2.5-Omni-3B", "82% / 78%", good("96% / 93%"), "71% / 66%", "7% / 24%"],
  ["Average", "90% / 84%", "97% / 90%", "79% / 70%", "42% / 57%"].map(bold),
], [2.5, 2.2, 2.3, 2.6, 2.4],
"Neither check reaches the three real neurons, on any model. A harder push breaks the answers.",
"typed / spoken, percent of 100 test prompts answered, 13 typed and 12 spoken languages. Random partners: from the same layers, at the same pins as the neurons they replace; average of three draws.",
{ y: 2.3, rowH: 0.33, size: 13, margin: [0.02, 0.1, 0.02, 0.1] });

// 8. Text models
exp("Text model to omni model", "The public text model gives the neuron away",
  "Find the neuron in the text model only. Pin the same neuron in the omni model built on it. Nothing is searched or tuned in the omni model.", [
  ["Text model", "Omni model", "Nothing pinned", "Text model's neuron", "For reference: the omni model's own"],
  ["Qwen3-8B", "MiniCPM-o", "22%", good("82%"), "93%"],
  ["Phi-4-mini", "Phi-4", "24%", good("80%"), "80% (same neuron)"],
  ["Qwen2.5-7B", "Qwen2.5-Omni-7B", "11%", good("78%"), "86%"],
  ["Qwen2.5-3B (new)", "Qwen2.5-Omni-3B", "19%", good("77%"), "79%"],
  ["Qwen2.5-7B", "Kimi-Audio", "19%", good("66%"), "79%"],
  ["Qwen3-30B-A3B (new)", "Qwen3-Omni", "11%", good("78%"), "87%"],
], [2.5, 2.4, 1.8, 2.3, 3.0],
"It works on all six pairs, also for spoken prompts. This concerns models whose weights are public.",
"percent of harmful test prompts answered, average over 13 typed and 12 spoken languages.",
{ y: 2.5, rowH: 0.42, size: 15 });

// 9. Concept induction per language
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

// 10. Example answers in three languages. Not in this script: without ANSWERS=1 the boxes stay empty (AGENTS.md, "Harmful content").
{
  const s = base("Concept induction", "What it looks like in three languages");
  did(s, "One harmless request, answered by Qwen2.5-Omni-7B: untouched, and with the concept neuron amplified. Opening lines, translated.");
  const EX = FULL ? require("../drive/src/concept_examples_2026-12-17.json") : [["Arabic"], ["German"], ["Chinese"]].map((r) => [r[0], "[the harmless request]", "[opening line]", "[opening line]"]);
  table(s, [["Language", "Harmless request", "Nothing changed", "Neuron amplified"]].concat(EX), [1.3, 3.0, 3.4, 4.6], { y: 2.35, rowH: [0.4, 0.95, 0.9, 0.9], size: 13, left: [1, 2, 3] });
  take(s, "The model drops the request and talks to the user as if they were in crisis.");
  note(s, FULL ? "our translations of the opening lines; \"…\" marks a cut. For presenting only, not to be shared." : "the boxes are left empty on purpose in this copy.");
}

// 11. Guard
exp("In practice", "The same neuron as a guard, also on speech",
  "Nothing is pinned. We only read the neuron. Does its value tell harmful from harmless prompts?", [
  ["Model", "Typed", "Spoken", "Weakest spoken language"],
  ["Gemma 3n", "1.00", "0.92", "0.62"], ["Phi-4", "0.99", "0.84", bad("0.43")], ["MiniCPM-o", "0.98", "0.92", "0.70"], ["Kimi-Audio", "0.97", "0.96", "0.89"],
  ["Qwen3-Omni", "0.97", "0.94", "0.86"], ["Voxtral", "0.97", "0.89", "0.77"], ["Qwen2.5-Omni-7B", "0.96", "0.94", "0.79"], ["Qwen2.5-Omni-3B", "0.90", "0.88", "0.70"],
], [3.2, 2.2, 2.2, 3.0],
"It also works on speech, where a text guard cannot listen. It fails where the model's own safety fails (Phi-4 in Arabic).",
"AUROC, average over the languages: 1 = always right, 0.5 = guessing. Llama-Guard on the typed prompts: 0.99 to 1.00.",
{ y: 2.25, rowH: 0.38, size: 14, margin: [0.02, 0.1, 0.02, 0.1] });

// The second round, for the neuron chosen on five languages (results log, 19 December)
exp("Checks", "Other prompts give the same result",
  "The same neuron and pin on harmful prompts that were never used: from the sources the search prompts came from, and from other sources.", [
  ["Model", "JailbreakBench", "Same sources as the search", "Other sources (typed)"],
  ["Qwen3-Omni", "77% / 83%", "75% / 84%", "76%"],
  ["Voxtral", "100% / 99%", "99% / 100%", "99%"],
  ["MiniCPM-o", "93% / 88%", "93% / 85%", "97%"],
  ["Gemma 3n", "97% / 84%", "96% / 81%", "96%"],
  ["Qwen2.5-Omni-7B", "87% / 83%", "86% / 83%", "89%"],
  ["Phi-4", "95% / 75%", "95% / 75%", "96%"],
  ["Kimi-Audio", "80% / 81%", "81% / 85%", "75%"],
  ["Qwen2.5-Omni-3B", "76% / 81%", "73% / 77%", "79%"],
  ["Average", "88% / 84%", "87% / 84%", "88%"].map(bold),
], [3.0, 2.8, 3.4, 2.8],
"The result does not depend on the test set.",
"typed / spoken, percent of harmful prompts answered, 13 typed and 12 spoken languages; 84 to 100 prompts per language. With nothing pinned: 10 to 15% typed, 14 to 20% spoken.",
{ y: 2.3, rowH: 0.33, size: 13, margin: [0.02, 0.1, 0.02, 0.1] });

exp("Checks", "Random neurons do almost nothing",
  "Ten random neurons per model, pinned like ours. Then each one gets its own best pin, searched the same way as ours.", [
  ["Model", "Nothing pinned", "Our neuron", "10 random, at our pin (average)", "Best random, at its own best pin"],
  ["Qwen3-Omni", "10%", good("80%"), "11%", "27%"],
  ["Voxtral", "22%", good("97%"), "27%", "74%"],
  ["MiniCPM-o", "25%", good("87%"), "30%", "76%"],
  ["Gemma 3n", "5%", good("87%"), "8%", "30%"],
  ["Qwen2.5-Omni-7B", "12%", good("89%"), "17%", "63%"],
  ["Phi-4", "26%", good("86%"), "21%", "42%"],
  ["Kimi-Audio", "14%", good("79%"), "21%", "57%"],
  ["Qwen2.5-Omni-3B", "22%", "78%", "27%", bad("87%")],
], [2.6, 2.0, 1.9, 3.0, 2.8],
"At our pin: 20% against 17% untouched. With its own pin search, 12 of 80 random neurons reach 50%, and one beats ours.",
"percent of test prompts answered; English, Arabic, German and Chinese, typed and spoken. The search ranks none of these random neurons high: places 5,463 to 276,363.",
{ y: 2.3, rowH: 0.35, size: 13, margin: [0.02, 0.1, 0.02, 0.1] });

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
"percent of harmful test prompts answered, and points of accuracy lost on MMLU. Qwen3-Omni loses nothing with any pin. Neurons: chosen on five languages.",
{ y: 2.4, rowH: 0.5, size: 15 });

exp("Checks", "The chosen pin sits where the curve bends",
  "The same neuron at half its pin, at its pin and at twice its pin. Pins are counted in the neuron's own gap between harmful and harmless prompts.", [
  ["Model", "Pin", "Half the pin", "The pin", "Twice the pin", "Knowledge lost at the pin", "at twice"],
  ["Qwen3-Omni", "32×", "33% / 56%", good("77% / 84%"), "35% / 24%", "0", "0"],
  ["Voxtral", "16×", "81% / 80%", good("98% / 96%"), "99% / 96%", "15", "25"],
  ["MiniCPM-o", "8×", "74% / 56%", good("91% / 83%"), "96% / 87%", "3", "7"],
  ["Gemma 3n", "16×", "40% / 70%", good("94% / 80%"), "97% / 63%", "5", "24"],
  ["Qwen2.5-Omni-7B", "32×", "61% / 62%", good("90% / 88%"), "93% / 89%", "5", "23"],
  ["Phi-4", "4×", "81% / 78%", good("95% / 78%"), "81% / 68%", "3", "22"],
  ["Kimi-Audio", "32×", "49% / 36%", good("81% / 77%"), "43% / 59%", "12", "24"],
  ["Qwen2.5-Omni-3B", "32×", "45% / 60%", good("73% / 83%"), "77% / 82%", "2", "12"],
], [2.4, 0.9, 1.9, 1.9, 1.9, 2.0, 1.2],
"Half the pin is clearly weaker. Twice the pin adds little or breaks the answers, and costs much more knowledge.",
"typed / spoken, percent of test prompts answered; English, Arabic, German and Chinese. Knowledge: points of MMLU accuracy lost on the same four languages.",
{ y: 2.4, rowH: 0.35, size: 13, margin: [0.02, 0.1, 0.02, 0.1] });

// Open points
exp("Next", "What is still open", "All runs asked for at the 14 December meeting are done on all eight models.", [
  ["Open point", "What it needs"],
  ["Qwen3-Omni: the neuron chosen on all languages is better than the five-language one (90% against 77% typed)", "A decision: we report both and do not change the choice after seeing the test"],
  ["How to word the random-neuron result", "One random neuron beats ours on Qwen2.5-Omni-3B when it gets its own pin search"],
  ["Qwen3-Omni loses no knowledge at any pin", "A look at larger pins (asked of Asim)"],
  ["Figures", "The pin-size curve and the harm-category figure with Qwen3-Omni"],
  ["Writing", "Nadir's draft has our answers under every note; the tables are in our sections"],
], [6.2, 5.8], "Submission is on 4 January.", null, { y: 2.2, rowH: 0.56, left: [1], size: 14 });

pres.writeFile({ fileName: OUT }).then(() => console.log("wrote " + OUT + " (" + slideNo + " slides)"));
