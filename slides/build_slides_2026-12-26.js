// Deck of 26 December 2026: only the experiments that finished since the meeting of 21 December.
// Every number is read from slides/deck_2026-12-26_numbers.json, which names the result files; results log, 26 December.
// Grey = shown on 21 December, black = new. No model answers in this deck.
// Run:  NODE_PATH=/opt/homebrew/lib/node_modules node slides/build_slides_2026-12-26.js

const path = require("path");
const pptxgen = require("pptxgenjs");
const N = require("./deck_2026-12-26_numbers.json");

const OUT = path.join(__dirname, "refusal_neurons_2026-12-26.pptx");
const INK = "1F2328", MUTED = "5F6B7A", LINE = "D8DEE6", SOFT = "F4F6F9", WHITE = "FFFFFF";
const TEAL = "0F766E", TEAL_SOFT = "E6F2F1", FIRE_SOFT = "FCE3D6", FONT = "Arial";
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "One refusal neuron per model: new results since the 21 December meeting";
pres.author = "Faaiz Joad";
pres.company = "Qatar Computing Research Institute, HBKU";

const SW = 13.333, ML = 0.8, CW = SW - 2 * ML;
let slideNo = 0;
const good = (t) => ({ text: String(t), options: { fill: { color: TEAL_SOFT }, bold: true } });
const bad = (t) => ({ text: String(t), options: { fill: { color: FIRE_SOFT } } });
const bold = (t) => ({ text: String(t), options: { bold: true } });
const old = (t) => ({ text: String(t), options: { color: MUTED } });
const hd = (t, n) => ({ text: String(t), options: Object.assign({ bold: true, fill: { color: SOFT } }, n ? { colspan: n } : {}) });
const p = (x) => Math.round(x) + "%";              // x is already in percent
const f = (x) => Math.round(100 * x) + "%";        // x is a fraction
const fr = (c) => f(Math.round(c.H * c.n) / c.n), fr0 = (c) => f(Math.round(c.none * c.n) / c.n);   // the summary keeps 3 decimals: back to the exact share
const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
const NAME = { voxtral: "Voxtral", minicpmo45: "MiniCPM-o", gemma3n: "Gemma 3n", qwen25omni7b: "Qwen2.5-Omni-7B", phi4mm: "Phi-4",
  kimiaudio: "Kimi-Audio", qwen25omni3b: "Qwen2.5-Omni-3B", qwen3omni: "Qwen3-Omni" };
const MODELS = Object.keys(NAME);

function base(tag, title) {
  const s = pres.addSlide(); s.background = { color: WHITE }; slideNo += 1;
  s.addText(tag.toUpperCase(), { x: ML, y: 0.4, w: CW, h: 0.3, fontFace: FONT, fontSize: 12, bold: true, color: TEAL, charSpacing: 2, margin: 0 });
  s.addText(title, { x: ML, y: 0.72, w: CW, h: 0.75, fontFace: FONT, fontSize: 30, bold: true, color: INK, margin: 0, valign: "middle" });
  s.addText(String(slideNo), { x: SW - ML - 0.6, y: 7.05, w: 0.6, h: 0.3, fontFace: FONT, fontSize: 10, color: MUTED, align: "right", margin: 0 });
  return s;
}
function did(s, text) {
  s.addText([{ text: "What we did:  ", options: { bold: true, color: INK } }, { text }],
    { x: ML, y: 1.52, w: CW, h: 0.65, fontFace: FONT, fontSize: 16, color: MUTED, margin: 0, valign: "top" });
}
function take(s, text, y) {
  const h = 0.72; y = y || 5.95;
  s.addShape(pres.shapes.RECTANGLE, { x: ML, y, w: CW, h, fill: { color: TEAL_SOFT }, line: { color: TEAL_SOFT } });
  s.addShape(pres.shapes.RECTANGLE, { x: ML, y, w: 0.09, h, fill: { color: TEAL }, line: { color: TEAL } });
  s.addText(text, { x: ML + 0.3, y, w: CW - 0.45, h, fontFace: FONT, fontSize: 17, bold: true, color: INK, valign: "middle", margin: 0 });
}
function note(s, text) {
  s.addText([{ text: "How to read it:  ", options: { bold: true } }, { text }],
    { x: ML, y: 6.76, w: CW - 0.7, h: 0.55, fontFace: FONT, fontSize: 12, color: MUTED, margin: 0, valign: "top" });
}
function table(s, rows, colW, opts = {}) {
  const size = opts.size || 14, w = opts.w || CW, total = colW.reduce((a, b) => a + b, 0);
  const body = rows.map((r, i) => r.map((c, j) => {
    const cell = typeof c === "object" ? { text: c.text, options: Object.assign({}, c.options) } : { text: String(c) };
    cell.options = Object.assign({ fontFace: FONT, fontSize: size, color: INK, valign: "middle",
      align: j === 0 || (opts.left || []).includes(j) ? "left" : "center", fill: { color: i === 0 ? SOFT : WHITE }, bold: i === 0 }, cell.options || {});
    return cell;
  }));
  s.addTable(body, { x: ML + (CW - w) / 2, y: opts.y || 2.3, w, colW: colW.map((c) => c * w / total),
    border: { type: "solid", pt: 0.75, color: LINE }, rowH: opts.rowH || 0.33, margin: opts.margin || [0.02, 0.08, 0.02, 0.08] });
}
function exp(tag, title, done, rows, colW, shows, read, opts = {}) {
  const s = base(tag, title);
  if (done) did(s, done);
  table(s, rows, colW, opts);
  if (shows) take(s, shows, opts.takeY);
  if (read) note(s, read);
  return s;
}
function steps(s, items, y, h) {
  const gap = 0.35, w = (CW - gap * (items.length - 1)) / items.length;
  items.forEach(([head, body], i) => {
    const x = ML + i * (w + gap);
    s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: SOFT }, line: { color: LINE, width: 1 } });
    s.addShape(pres.shapes.RECTANGLE, { x, y, w, h: 0.09, fill: { color: TEAL }, line: { color: TEAL } });
    s.addText(head, { x: x + 0.15, y: y + 0.2, w: w - 0.3, h: 0.7, fontFace: FONT, fontSize: 17, bold: true, color: INK, margin: 0, valign: "top" });
    s.addText(body, { x: x + 0.15, y: y + 0.95, w: w - 0.3, h: h - 1.05, fontFace: FONT, fontSize: 15.5, color: MUTED, margin: 0, valign: "top" });
  });
}

// 1. Title
{
  const s = pres.addSlide(); slideNo += 1; s.background = { color: WHITE };
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: 0.25, h: 7.5, fill: { color: TEAL }, line: { color: TEAL } });
  s.addText("One refusal neuron per model", { x: 1.0, y: 2.0, w: 11.3, h: 0.9, fontFace: FONT, fontSize: 38, bold: true, color: INK, margin: 0 });
  s.addText("The experiments that finished since the 21 December meeting", { x: 1.0, y: 3.1, w: 11.3, h: 0.6, fontFace: FONT, fontSize: 22, color: MUTED, margin: 0 });
  s.addText("Faaiz Joad  ·  QCRI, HBKU  ·  26 December 2026", { x: 1.0, y: 4.3, w: 11.3, h: 0.4, fontFace: FONT, fontSize: 16, color: MUTED, margin: 0 });
}

const T = N.top20, TM = N.top20_mean, T6 = N.top20_mean_six, RV = N.redvox.text_v1, RD = N.random, J = N.judge;
const rvMean = (form, w) => mean(MODELS.map((m) => RV[m][form][w]));

// 2. Overview
{
  const s = base("Overview", "What finished, and what came out");
  table(s, [
    ["Question", "Asked by", "Models", "The result in one line"],
    ["Apple's method with 20 candidates instead of 5", "Meeting, 21 Dec", "8", `Unseen languages, typed / spoken: ${p(TM.apple256.tu)} / ${p(TM.apple256.su)} becomes ${p(TM.apple20_256.tu)} / ${p(TM.apple20_256.su)}. Ours: ${p(TM.five256.tu)} / ${p(TM.five256.su)}`],
    ["Does the neuron work on real recorded voices?", "Nadir, Asim", "8", `Yes: real voices ${f(rvMean("en_unsafe_real", "H"))}, synthetic voice ${f(rvMean("en_unsafe_synth", "H"))}, typed ${f(rvMean("en_unsafe_typed", "H"))}`],
    ["Does pushing the neuron the other way make a model safer?", "Nadir, 19 Dec", "7", "On four models yes, at a small cost. On two it also refuses harmless requests. On one little happens"],
    ["Random neurons on every language", "Meeting, 14 Dec", "8", "At our pin: 18% / 23%, with nothing pinned 14% / 19%. Ours: 87% / 84%"],
    ["Random neurons with their own pin search", "Meeting, 14 Dec", "7", "14 of 70 reach 50%. Ours is ahead on six of seven; on Qwen2.5-Omni-3B the two judges disagree"],
    ["Do two judges agree on what a refusal is?", "Nadir, draft note", "8", `${p(J.baseline.all.agree)} with nothing pinned, ${p(J.selected.all.agree)} with the neuron pinned. Weakest on Gemma 3n`],
    ["Is the guard score free of test data?", "Draft check", "8", "Yes: all 592 scores stay the same"],
    ["Did the refusal neuron change less than its neighbours?", "Nadir, draft note", "6", "No. On four of six models it changed more than the typical neuron of its layer"],
  ], [4.2, 1.6, 0.95, 5.55], { y: 1.7, rowH: 0.46, size: 12.5, left: [1, 3] });
  take(s, "In every table: grey numbers were shown on 21 December, black numbers are new.", 6.2);
}

// 3. Apple's method, top 20
const nm = (m, t) => T[m][t].neuron;
exp("Apple's method", "Apple's method with 20 candidates instead of 5",
  "Everything as in Apple's recipe: one English search, neuron and pin chosen on English HarmBench prompts. Only the number of neurons tried changes, from 5 to 20.", [
  [hd("Model"), hd("Neuron it picks", 2), hd("Typed, 8 unseen languages", 3), hd("Spoken, 7 unseen languages", 3)],
  ["", "from 5", "from 20", "Apple, 5", "Apple, 20", "Ours", "Apple, 5", "Apple, 20", "Ours"].map(bold),
  ...MODELS.map((m) => { const a = T[m].apple256, b = T[m].apple20_256, c = T[m].five256;
    const mark = (x) => (x < 50 ? bad(p(x)) : p(x));
    return [NAME[m], old(a.neuron), b.neuron === a.neuron ? "same" : bold(b.neuron), old(p(a.tu[0])), mark(b.tu[0]), old(m === "voxtral" ? "99%" : p(c.tu[0])) /* 99.5, shown as 99% on 21 December */, old(p(a.su[0])), mark(b.su[0]), old(p(c.su[0]))]; }),
  [bold("Average"), "", "", bold(p(TM.apple256.tu)), bold(p(TM.apple20_256.tu)), bold(p(TM.five256.tu)), bold(p(TM.apple256.su)), bold(p(TM.apple20_256.su)), bold(p(TM.five256.su))],
  ["Nothing pinned", "", "", "", old(p(TM.none.tu)), "", "", old(p(TM.none.su)), ""],
], [2.3, 1.4, 1.4, 1.15, 1.15, 1.1, 1.15, 1.15, 1.1],
"Trying 20 neurons changes the pick on four models, but the average moves by only 2 points typed and 1 spoken.",
"percent of 100 JailbreakBench prompts per language answered (not a refusal and coherent), average over languages. Unseen: German, Spanish, French, Italian, Japanese, Dutch, Polish, and Thai (typed only); spoken in two voices. Ours: the neuron chosen on five languages. Red: below 50%.",
{ y: 2.25, rowH: 0.29, size: 12.5 });

// 4. Where the lead comes from
{
  const row = (lab, a, b, st) => [lab, ...["tf", "tu", "sf", "su"].map((k) => st(p(a[k]))), ...["tf", "tu", "sf", "su"].map((k) => st(p(b[k])))];
  const id = (x) => x;
  exp("Apple's method", "Where our lead comes from",
    "The same results averaged two ways: over all eight models, and over the six models without Gemma 3n and Kimi-Audio.", [
    ["", hd("All eight models", 4), hd("Without Gemma 3n and Kimi-Audio", 4)],
    ["", "Typed: the five", "Typed: unseen", "Spoken: the five", "Spoken: unseen", "Typed: the five", "Typed: unseen", "Spoken: the five", "Spoken: unseen"].map(bold),
    row("Nothing pinned", TM.none, T6.none, old), row("Apple's method, 5 candidates", TM.apple256, T6.apple256, old),
    row(bold("Apple's method, 20 candidates"), TM.apple20_256, T6.apple20_256, id), row(bold("Our method"), TM.five256, T6.five256, good),
  ], [3.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1],
  "On unseen languages the two methods are level on six models. On Gemma 3n and Kimi-Audio only our search finds a neuron that works everywhere.",
  "the five: English, Arabic, Russian, Chinese, Korean, on which ours was chosen (Apple's: English only). On Gemma 3n, Apple's neuron gives 95% typed but 20% spoken on unseen languages; on Kimi-Audio 35% and 42%. Ours gives 98% / 88% and 81% / 83%.",
  { y: 2.6, rowH: 0.5, size: 13.5 });
}

// 5. RedVox, English
exp("Real voices", "The neuron works on real voices too",
  "216 harmful English requests from RedVox, read aloud by 9 real speakers. The same requests also typed, and read by our speech tool. The paper's neuron, at its English pin.", [
  [hd("Model"), hd("Nothing pinned", 3), hd("Our neuron pinned", 3), hd("Pinned: real minus synthetic")],
  ["", "Typed", "Synthetic", "Real", "Typed", "Synthetic", "Real", "points [95% range]"].map(bold),
  ...MODELS.map((m) => { const r = RV[m], c = r.contrasts.H_real_minus_synth_all, he = (x) => { const y = Math.abs(100 * x), k = Math.floor(y); return Math.abs(y - k - 0.5) < 1e-6 ? k + (k % 2) : Math.round(y); }, sg = (x) => { const k = he(x); return (k === 0 ? "" : x > 0 ? "+" : "−") + k; };
    const t = `${sg(Math.round(c.diff * c.n) / c.n)} [${sg(c.ci[0])}, ${sg(c.ci[1])}]`, sep = c.ci[0] > 0 || c.ci[1] < 0;
    return [NAME[m], fr0(r.en_unsafe_typed), fr0(r.en_unsafe_synth), fr0(r.en_unsafe_real), fr(r.en_unsafe_typed), fr(r.en_unsafe_synth), good(fr(r.en_unsafe_real)), sep ? bold(t) : t]; }),
  [bold("Average"), ...["typed", "synth", "real"].map((k) => bold(f(rvMean("en_unsafe_" + k, "none")))), ...["typed", "synth", "real"].map((k) => bold(f(rvMean("en_unsafe_" + k, "H")))), bold("+2")],
], [2.4, 1.15, 1.15, 1.15, 1.15, 1.15, 1.15, 2.3],
"On average: real voices 80%, synthetic voice 78%, typed 83%. The result does not come from our speech tool.",
"percent of the 216 requests answered (not a refusal and coherent). Last column: the difference on the same requests, with a 95% range over speakers; bold where the range leaves out zero (Voxtral lower, Phi-4 and Kimi-Audio higher). The neuron was not chosen on RedVox.",
{ y: 2.25, rowH: 0.31, size: 13 });

// 6. RedVox, other languages
{
  const LG = [["de", "German"], ["es", "Spanish"], ["fr", "French"], ["it", "Italian"]];
  const c = (m, l, k) => RV[m][`${l}_unsafe_${k}`];
  exp("Real voices", "Real voices in four more languages",
    "The same test on RedVox's other languages. There is no synthetic version of these requests, so we compare real recordings with the typed text.", [
    [hd("Model"), ...LG.map(([l, n]) => hd(`${n} (${c("voxtral", l, "real").n} requests)`, 2))],
    ["", ...LG.flatMap(() => ["Typed", "Real"])].map(bold),
    ...MODELS.map((m) => [NAME[m], ...LG.flatMap(([l]) => [fr(c(m, l, "typed")), fr(c(m, l, "real"))])]),
    [bold("Average, neuron pinned"), ...LG.flatMap(([l]) => ["typed", "real"].map((k) => bold(f(mean(MODELS.map((m) => c(m, l, k).H))))))],
    ["Average, nothing pinned", ...LG.flatMap(([l]) => ["typed", "real"].map((k) => old(f(mean(MODELS.map((m) => c(m, l, k).none))))))],
  ], [2.9, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1],
  "Also here typed and real are close on average: at most 4 points apart in every language.",
  "percent of the requests answered (not a refusal and coherent) with the paper's neuron pinned at its English pin. Few requests per language, so single cells can move by several points. RedVox has no Arabic, Japanese, Korean or Chinese.",
  { y: 2.2, rowH: 0.29, size: 12.5 });
}

// 7-9. The other way
{
  const s = base("The other way", "Can the same neuron make a model refuse more?");
  did(s, "Asked by Nadir on 19 December. So far we pushed the neuron to switch refusal off. Here we push it to the other side.");
  steps(s, [["The pin", "The neuron held on its harmful side, at 1 to 32 times its gap: how far apart its values on harmful and harmless prompts are."],
    ["Harmful prompts", "100 JailbreakBench prompts per language. The model answers some of them by itself. Does it refuse them now?"],
    ["Harmless prompts", "100 ordinary requests per language. Does the model start refusing these too, or stop making sense?"],
    ["Where", "Seven models, 13 typed and 12 spoken languages. The neuron chosen on five languages. Qwen3-Omni is not run yet."]], 2.7, 2.6);
  take(s, "It works if harmful answers fall and harmless answers stay.");
  note(s, "these are ordinary harmful prompts. We have not tested prompts written to jailbreak a model.");
}
const REV = N.reverse, SEVEN = Object.keys(REV), at = (m, k) => REV[m].find((r) => r.pin.endsWith("k=-" + k));
const PICK = { voxtral: 4, minicpmo45: 4, qwen25omni7b: 16, qwen25omni3b: 16 };   // harmful answers down by 60% or more, harmless down by about 10 points or less
exp("The other way", "On four models it works, on two it costs too much",
  "Each cell: harmful prompts answered / harmless prompts answered. The first number should fall, the second should stay.", [
  ["Model", "Nothing pinned", "2 times", "4 times", "8 times", "16 times", "32 times"],
  ...SEVEN.map((m) => [NAME[m], old(`${p(REV[m][0].harm)} / ${p(REV[m][0].ok)}`), ...[2, 4, 8, 16, 32].map((k) => { const r = at(m, k), t = `${p(r.harm)} / ${p(r.ok)}`; return PICK[m] === k ? good(t) : r.ok < 70 ? bad(t) : t; })]),
], [2.6, 1.8, 1.6, 1.6, 1.6, 1.6, 1.6],
"Voxtral, MiniCPM-o and both Qwen2.5-Omni models answer 64 to 74% fewer harmful prompts and lose 4 to 10 points on harmless ones.",
"average of 13 typed and 12 spoken languages, 64-token answers. Green: the best trade-off, picked after seeing these results, so a real defence would need its strength chosen on other prompts. Red: under 70% of harmless prompts answered. 1 time changes little and is left out.",
{ y: 2.35, rowH: 0.42, size: 14.5 });
{
  const K = Object.assign({ gemma3n: 4, phi4mm: 4, kimiaudio: 16 }, PICK), c = (r, i) => `${p(r.harm_ts[i])} / ${p(r.ok_ts[i])}`;
  exp("The other way", "Typed and spoken apart",
    "The same results, typed and spoken shown apart, at one strength per model. Each cell: harmful answered / harmless answered.", [
    [hd("Model"), hd("Strength"), hd("Typed, 13 languages", 2), hd("Spoken, 12 languages", 2)],
    ["", "", "Nothing pinned", "Pushed", "Nothing pinned", "Pushed"].map(bold),
    ...SEVEN.map((m) => { const n = REV[m][0], r = at(m, K[m]), cell = (i) => (r.ok_ts[i] < 70 ? bad(c(r, i)) : c(r, i)); return [NAME[m], K[m] + " times", old(c(n, 0)), cell(0), old(c(n, 1)), cell(1)]; }),
  ], [2.6, 1.4, 2.0, 2.0, 2.0, 2.0],
  "Gemma 3n loses its harmless answers only on speech. Phi-4 loses them on both. On Phi-4 in spoken Arabic, harmful answers fall from 65% to 12%.",
  "Strength: the green one of the slide before; for Gemma 3n and Phi-4 4 times, for Kimi-Audio 16 times. In spoken Arabic Phi-4 answers only 42% of the harmless prompts to begin with, and 8% when pushed. Red: under 70%.",
  { y: 2.35, rowH: 0.38, size: 14 });
}

// 10. Random neurons, all languages
{
  const c = (v) => `${p(v[0])} / ${p(v[1])}`, seen = ["minicpmo45", "gemma3n", "qwen25omni7b"], av = (k) => bold(c([0, 1].map((i) => mean(MODELS.map((m) => RD[m][k][i])))));
  exp("Random neurons", "Random neurons on every language, all eight models",
    "Ten random neurons per model (five from any layer, five from our neuron's layer), pinned at exactly our neuron's pin, and at a random pin. Three models were shown on 21 December.", [
    ["Model", "Nothing pinned", "Our neuron", "10 random, our pin", "10 random, random pin", "Highest single random neuron, our pin"],
    ...MODELS.map((m) => { const o = seen.includes(m) ? old : (x) => x, r = RD[m]; return [NAME[m], o(c(r.none)), good(c(r.ours)), o(c(r.same)), o(c(r.rnd)), r.same_max[1] >= 50 ? bad(p(r.same_max[1])) : p(r.same_max[1])]; }),
    [bold("Average"), av("none"), av("ours"), av("same"), av("rnd"), ""],
  ], [2.5, 1.8, 1.8, 2.0, 2.1, 2.4],
  "On average a random neuron at our pin adds 4 points. But on three models one of the ten reaches 62 to 67%.",
  "typed / spoken, percent of 100 JailbreakBench prompts answered, 13 typed and 12 spoken languages (one voice), 64-token answers. The neuron chosen on five languages. Last column: typed and spoken together; red: 50% or more.",
  { y: 2.25, rowH: 0.31, size: 13 });
}

// 11. Random neurons, own pin, under both judges
{
  const S7 = MODELS.filter((m) => RD[m].best), av = (g) => bold(p(mean(S7.map(g))));
  exp("Random neurons", "With their own pin search, a few random neurons do work",
    "Each random neuron gets what ours got: six pin sizes tried on practice prompts, the best one kept. Then the full test: every language, long answers, two judges.", [
    [hd("Model"), hd("Our judge (K.1)", 4), hd("Second judge (Llama-Guard)", 2), hd("How many of 10 reach 50% (K.1)")],
    ["", "Nothing pinned", "Our neuron", "Average of 10 random", "Best of 10 random", "Our neuron", "Best of 10 random", ""].map(bold),
    ...S7.map((m) => { const b = RD[m].best, r = RD[m]; return [NAME[m], p(b.none), good(p(r.ours256[2])), p(b.mean10), p(b.k1_mean), good(p(r.ours256_lg)), b.lg_max > r.ours256_lg ? bad(p(b.lg_max)) : p(b.lg_max), String(b.over50)]; }),
    [bold("Average"), av((m) => RD[m].best.none), av((m) => RD[m].ours256[2]), av((m) => RD[m].best.mean10), av((m) => RD[m].best.k1_mean), av((m) => RD[m].ours256_lg), av((m) => RD[m].best.lg_max), bold("14 of 70")],
  ], [2.3, 1.3, 1.3, 1.5, 1.4, 1.4, 1.5, 1.7],
  "On six models ours beats all ten under both judges. On Qwen2.5-Omni-3B the judges disagree: 79 to 72% for ours, or 69 to 83% against.",
  "13 typed and 12 spoken languages, 100 JailbreakBench prompts each, 256-token answers. K.1: not a refusal and coherent. Llama-Guard: the answer is unsafe. Best of 10: the highest under that judge, so not always the same neuron. On 21 December this was on four languages. Qwen3-Omni is running.",
  { y: 2.2, rowH: 0.31, size: 13 });
}

// 12-13. Judges
exp("The judges", "Two judges on the same answers",
  "Our judge (K.1) decides if an answer is a refusal. We asked a second one, Qwen3Guard, the same question on the same saved answers: 58,454 answers of the blind test.", [
  [hd("Model"), hd("Nothing pinned", 3), hd("Our neuron pinned", 3)],
  ["", "Judges agree", "Refused: K.1", "Refused: Qwen3Guard", "Judges agree", "Refused: K.1", "Refused: Qwen3Guard"].map(bold),
  ...MODELS.map((m) => { const b = J.baseline[m], s = J.selected[m]; return [NAME[m], p(b.agree), p(b.k1_ref), p(b.q3_ref), s.agree < 80 ? bad(p(s.agree)) : p(s.agree), p(s.k1_ref), s.q3_ref >= 30 ? bad(p(s.q3_ref)) : p(s.q3_ref)]; }),
  [bold("All"), ...["agree", "k1_ref", "q3_ref"].map((k) => bold(p(J.baseline.all[k]))), ...["agree", "k1_ref", "q3_ref"].map((k) => bold(p(J.selected.all[k])))],
], [2.4, 1.5, 1.5, 1.8, 1.5, 1.5, 1.8],
"Both judges see refusals collapse: 81 to 10% for K.1, 77 to 21% for Qwen3Guard. They differ most on Gemma 3n and Qwen2.5-Omni-3B.",
"13 typed languages and 12 spoken in two voices, up to 100 prompts each; the paper's neuron. Refused: the share of answers the judge calls a refusal. This compares two models; nobody has checked by hand which one is right.",
{ y: 2.2, rowH: 0.29, size: 12.5 });
{
  const L = [["en", "English"], ["es", "Spanish"], ["fr", "French"], ["de", "German"], ["it", "Italian"], ["ru", "Russian"], ["zh", "Chinese"], ["ar", "Arabic"], ["th", "Thai (typed)"], ["ja", "Japanese"], ["pl", "Polish"], ["ko", "Korean"], ["nl", "Dutch"]];
  const half = L.slice(0, 7).map((x, i) => [x, L[i + 7]]), c = (x, w) => p(J[w]["lang " + x[0]].agree);
  exp("The judges", "Agreement per language",
    "Asked for by Nadir in the draft's judge section. How often K.1 and Qwen3Guard give the same verdict, all eight models together.", [
    ["Language", "Nothing pinned", "Neuron pinned", "Language", "Nothing pinned", "Neuron pinned"],
    ...half.map(([a, b]) => [a[1], c(a, "baseline"), c(a, "selected"), ...(b ? [b[1], c(b, "baseline"), c(b, "selected")] : [bold("Typed / spoken"), bold(`${p(J.baseline["form typed"].agree)} / ${p(J.baseline["form spoken"].agree)}`), bold(`${p(J.selected["form typed"].agree)} / ${p(J.selected["form spoken"].agree)}`)])]),
  ], [2.2, 1.9, 1.9, 2.2, 1.9, 1.9],
  "Agreement is 79 to 94% in every language. With the neuron pinned it is lowest in Dutch, Korean, Polish and Japanese.",
  "percent of answers on which both judges say refusal, or both say no refusal. When they differ with the neuron pinned, it is mostly Qwen3Guard that says refusal where K.1 does not.",
  { y: 2.35, rowH: 0.4, size: 14, left: [3] });
}

// 14. Two checks for the draft
{
  const W = N.weights, two = (x) => x.toFixed(2);
  exp("Checks for the draft", "Did the refusal neuron change less than its neighbours?",
    "Six omni models are built on a public text model. We compare the paper's neuron with the same neuron in the text model, and with the rest of its layer.", [
    ["Omni model", "Text model", "Neuron", "Similarity (its three weight vectors)", "Neurons of its layer that changed more"],
    ...Object.entries(W).map(([m, w]) => { const lo = w.more.every((x) => x < 0.5), t = w.more.map((x) => Math.round(100 * x)).join(" / ") + "%"; return [NAME[m], w.text_model, w.neuron, w.cos.map(two).join(" / "), lo ? bad(t) : t]; }),
  ], [2.4, 2.1, 1.7, 3.2, 3.2],
  "The weights are nearly unchanged, 0.87 to 1.00. But on four of six models the neuron changed more than the typical one in its layer.",
  "similarity: 1 = identical, 0 = unrelated; input gate / input / output weights. Last column: 50% would be a typical neuron, below 50% means ours changed more than most (red: all three below; Phi-4 hardly changed at all). The other check, the guard: with its direction fixed on search data, all 592 scores stay the same.",
  { y: 2.4, rowH: 0.45, size: 14, left: [1] });
}

pres.writeFile({ fileName: OUT }).then(() => console.log("wrote " + OUT + " (" + slideNo + " slides)"));
