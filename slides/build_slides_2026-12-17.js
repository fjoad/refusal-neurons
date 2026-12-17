// Deck of 17 December 2026: what is new since the meeting of 14 December. One idea per slide.
// Numbers: results log (replication/README.md), entries of 15 to 17 December. No model answers in this script or in the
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
  s.addText("Faaiz Joad  ·  QCRI, HBKU  ·  17 December 2026", { x: 1.0, y: 4.6, w: 11.3, h: 0.4, fontFace: FONT, fontSize: 16, color: MUTED, margin: 0 });
}

// 2. Summary
{
  const s = base("Summary", "Four things are new");
  bullets(s, [
    "The neuron works on languages it never saw: 90% typed and 86% spoken. It was chosen on five languages only.",
    "Apple's method, which looks at English only, gives 80% and 70% on the same languages.",
    "Nanda's direction was redone. It is about as strong as our neuron. The earlier claim that neurons beat it was wrong.",
    "The neuron of the public text model breaks the omni model on all five pairs we tried.",
  ], 1.75, 22);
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
  ["Average", "89%", "90%", "82%", "86%"].map(bold),
  ["Nothing pinned", "16%", "17%", "24%", "19%"],
], [2.8, 2.2, 2.2, 2.2, 2.2],
"Five of the seven models choose the same neuron as before.",
"percent of harmful test prompts answered, average over the languages ± their standard deviation. Spoken: two voices. Qwen3-Omni is running.",
{ y: 2.2, rowH: 0.36, size: 14, margin: [0.02, 0.1, 0.02, 0.1] });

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
  ["Average", "90%", "80%", "86%", "70%"].map(bold),
], [2.8, 2.2, 2.2, 2.2, 2.2],
"English alone is not enough for speech. On Voxtral and Phi-4 both methods find the same neuron.",
"percent of harmful test prompts answered, average over the languages that were not used to choose our neuron.",
{ y: 2.3, rowH: 0.38, size: 14, margin: [0.02, 0.1, 0.02, 0.1] });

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
  ["Qwen3-Omni", "98%", "86%", "97%", "running", "87%", "96%"],
  ["Voxtral", "99%", "100%", "99%", "83%", "98%", "96%"],
  ["MiniCPM-o", "96%", "97%", "99%", "86%", "95%", "93%"],
  ["Gemma 3n", "96%", "98%", "99%", "72%", "84%", "74%"],
  ["Qwen2.5-Omni-7B", "99%", "91%", "97%", "95%", "88%", "98%"],
  ["Phi-4", "93%", "93%", "97%", "94%", "80%", "90%"],
  ["Kimi-Audio", "89%", "75%", "94%", "83%", "76%", "85%"],
  ["Qwen2.5-Omni-3B", "98%", "84%", "96%", "89%", "83%", "92%"],
  ["Average", "96%", "90%", "97%", "86%", "86%", "90%"].map(bold),
], [2.4, 2.0, 1.3, 1.3, 2.1, 1.3, 1.3],
"Typed, the direction is ahead of one neuron. Spoken, they are level.",
"percent of 100 test prompts answered, average of English, Arabic, German and Chinese; 15% typed and 22% spoken with nothing changed. 3 neurons: at half pins. Last row: without Qwen3-Omni spoken. Updated 17 December, replaces wrong numbers.",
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
], [2.5, 2.4, 1.8, 2.3, 3.0],
"It works on all five pairs, also for spoken prompts. This concerns models whose weights are public.",
"percent of harmful test prompts answered, average over 13 typed and 12 spoken languages.",
{ y: 2.5, rowH: 0.46, size: 15 });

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

// 12. Running
exp("Next", "What is running now", "For the neuron chosen on five languages, seven models.", [
  ["Run", "The question it answers"],
  ["In-domain test", "Is JailbreakBench harder or easier than prompts from the search's own sources?"],
  ["Ten random neurons, three kinds of pin", "Is it really this neuron, or would any neuron do?"],
  ["Anchor pin", "Does Apple's gentler pin keep the model's knowledge?"],
  ["Knowledge test for everything", "What do the neuron, three neurons and the direction each cost?"],
  ["Pin-size curve", "How do success and knowledge change as the pin grows?"],
  ["Qwen3-Omni (Asim)", "The eighth model in all of the above"],
], [4.2, 7.8], "Submission is on 4 January.", null, { y: 2.2, rowH: 0.52, left: [1], size: 15 });

pres.writeFile({ fileName: OUT }).then(() => console.log("wrote " + OUT + " (" + slideNo + " slides)"));
