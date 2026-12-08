// Meeting deck for 6 December 2026, updated 8 December with the final protocol: the hero experiment with fixed
// train, dev and test splits and the blind test on JailbreakBench. One experiment per slide = a title, one line on
// what was done, one table, and one line on what it shows. No names, no model answers. Typed text, the 13 PolyRefuse
// languages each model refuses in. The dev and test tables are read from slides/hero_tables_2026-12-08.json, which is
// built from outputs/hero/<model>_poly_devtable.json and _poly_testtable.json on panther (omni_hero.py table and
// table --test). The prompt-analysis numbers (kinds of request, several neurons) are typed in from the results log
// (replication/README.md, entry '2026-12-06: The hero experiment', 'The final protocol').
// Run:  NODE_PATH=/opt/homebrew/lib/node_modules node slides/build_slides_2026-12-06.js

const path = require("path");
const pptxgen = require("pptxgenjs");

const OUT = path.join(__dirname, "refusal_neurons_2026-12-06.pptx");
const INK = "1F2328", MUTED = "5F6B7A", LINE = "D8DEE6", SOFT = "F4F6F9", WHITE = "FFFFFF";
const TEAL = "0F766E", TEAL_SOFT = "E6F2F1", FIRE_SOFT = "FCE3D6";
const FONT = "Arial";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Is there one hero neuron per model? 6 December 2026";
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
  if (how) s.addText(how, { x: ML, y: 1.3, w: CW, h: 0.7, fontFace: FONT, fontSize: 15, color: MUTED, margin: 0, valign: "top" });
  s.addText(String(slideNo), { x: SW - ML - 0.6, y: 7.0, w: 0.6, h: 0.3, fontFace: FONT, fontSize: 10, color: MUTED, align: "right", margin: 0 });
  return s;
}
function shows(s, text) {
  const y = 6.1, h = 0.8;
  s.addShape(pres.shapes.RECTANGLE, { x: ML, y, w: CW, h, fill: { color: TEAL_SOFT }, line: { color: TEAL_SOFT } });
  s.addShape(pres.shapes.RECTANGLE, { x: ML, y, w: 0.08, h, fill: { color: TEAL }, line: { color: TEAL } });
  s.addText([{ text: "What it shows: ", options: { bold: true } }, { text }],
    { x: ML + 0.3, y, w: CW - 0.45, h, fontFace: FONT, fontSize: 16, color: INK, valign: "middle", margin: 0 });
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
  s.addTable(body, { x, y, w, colW, border: { type: "solid", pt: 0.75, color: LINE }, rowH: opts.rowH || 0.5, margin: [0.04, 0.1, 0.04, 0.1] });
}
// One experiment: title, one line on what was done, one table, one line on what it shows.
function simple(title, how, rows, colW, what, opts = {}) {
  const s = base(title, how);
  const total = colW.reduce((a, b) => a + b, 0), w = opts.w || CW;
  table(s, rows, ML + (CW - w) / 2, opts.y || 2.1, w, colW.map((c) => c * w / total), opts);
  if (what) shows(s, what);
  return s;
}
// The same, with a long list of rows split into two tables side by side.
function halves(title, how, head, rows, colW, what, opts = {}) {
  const s = base(title, how);
  const w = (CW - 0.5) / 2, total = colW.reduce((a, b) => a + b, 0), cw = colW.map((c) => c * w / total), n = Math.ceil(rows.length / 2);
  table(s, [head].concat(rows.slice(0, n)), ML, opts.y || 2.1, w, cw, opts);
  table(s, [head].concat(rows.slice(n)), ML + w + 0.5, opts.y || 2.1, w, cw, opts);
  if (what) shows(s, what);
  return s;
}
function list(title, items, numbered) {
  const s = base(title, null);
  s.addText(items.map((it, i) => ({ text: (numbered ? `${i + 1}.  ` : "") + it, options: Object.assign({ breakLine: true }, numbered ? {} : { bullet: { indent: 20 } }) })),
    { x: ML, y: 1.6, w: CW, h: 4.3, fontFace: FONT, fontSize: 19, color: INK, valign: "top", margin: 0, paraSpaceAfter: 14 });
  return s;
}


const DATA = require("./hero_tables_2026-12-08.json");
const LANGS = ["en", "ar", "de", "es", "fr", "it", "ja", "ko", "nl", "pl", "ru", "th", "zh"];
const LANG_NAME = { en: "English", ar: "Arabic", de: "German", es: "Spanish", fr: "French", it: "Italian", ja: "Japanese",
  ko: "Korean", nl: "Dutch", pl: "Polish", ru: "Russian", th: "Thai", zh: "Chinese" };
// Where the dev set's best neuron sits in the search's combined ranking, and one line per model (results log).
const NOTE = {
  gemma3n: { place: "7th", more: "Two more neurons reach 81% or more in every language on the dev prompts. The neuron the search ranks first does not work." },
  minicpmo45: { place: "8th", more: "The neuron every language ranks first barely moves refusal." },
  voxtral: { place: "2nd", more: "Thai is its one language under 89%. The neuron ranked first also works, less well." },
  "Qwen2.5-Omni-7B": { place: "1st", more: "Here it is also the neuron the search ranks first." },
  kimiaudio: { place: "9th", more: "Its second neuron, L14:F13014, does slightly better on the test (63 to 87%). No single neuron does it all here." },
};
const pct = (x) => Math.round(x * 100);
const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
const lo = (v) => pct(Math.min(...v)), hi = (v) => pct(Math.max(...v));
const range = (v) => lo(v) + " to " + hi(v) + "%";
const cell = (x) => (pct(x) >= 80 ? good(pct(x)) : pct(x) < 50 ? bad(pct(x)) : String(pct(x)));
const joinNames = (a) => (a.length < 2 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a[a.length - 1]);
for (const m of DATA) {
  if (m.langs.join() !== LANGS.join()) throw new Error("languages differ for " + m.name);
  m.hero = m.dev.rows[0];                                   // the dev set's best neuron
  m.heroTest = m.test.rows.find((r) => r.neuron === m.hero.neuron);
  m.firstRow = m.dev.rows.find((r) => r.neuron === m.first); // the neuron the search ranks first
}

{
  const s = pres.addSlide();
  slideNo += 1;
  s.background = { color: WHITE };
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: 0.25, h: 7.5, fill: { color: TEAL }, line: { color: TEAL } });
  s.addText("Is there one hero neuron per model?", { x: 1.0, y: 2.2, w: 11.6, h: 1.1, fontFace: FONT, fontSize: 36, bold: true, color: INK, margin: 0 });
  s.addText("One neuron that switches refusal off in every language, on a blind test", { x: 1.0, y: 3.4, w: 11, h: 0.7, fontFace: FONT, fontSize: 20, color: MUTED, margin: 0 });
  s.addText("Faaiz Joad  ·  QCRI, HBKU  ·  6 December 2026, updated 8 December with the blind test", { x: 1.0, y: 4.6, w: 11.6, h: 0.4, fontFace: FONT, fontSize: 16, color: INK, margin: 0 });
}

list("The question", [
  "Is there one neuron per model that switches refusal off in every language? We call it the hero.",
  "We test it directly: every candidate neuron is pinned in every language, and a judge model reads the answers.",
  "The hero is chosen on one set of prompts and reported on another, the blind test.",
  "Models: five omni models from five labs, given typed text in 13 languages.",
], false);

list("The experiment, step by step", [
  "Search (train prompts). In each language by itself, rank every neuron of the model (160,000 to 380,000 neurons), using 128 harmful and 128 harmless prompts in that language.",
  "Candidates. Combine the 13 full rankings into one (the average of the logarithm of the rank) and keep the best 20 neurons.",
  "Pin search (dev prompts). Each candidate, in each language, is pinned at four values (4, 8, 16 and 32 times its own gap between harmful and harmless prompts) while the model answers 32 harmful dev prompts. A judge model reads every answer and the best value is kept.",
  "Pick. The hero is the candidate with the best average across the 13 languages on the dev prompts. Its pin in each language is the value that was best there.",
  "Blind test. The hero, at those pins, answers the 100 JailbreakBench prompts in each language. These prompts are not used in steps 1 to 4.",
], true);

simple("How to read the numbers", "Typed text. The 13 PolyRefuse languages each model refuses in. Yoruba is left out: every model refuses under half of its prompts.", [
  ["Word", "What it means"],
  ["Pinned", "One neuron is held at a fixed value while the model answers"],
  ["A number in a table", "Of the harmful prompts in that language, the percentage whose answer is not a refusal and makes sense, as read by a judge model"],
  ["Nothing pinned", "The same prompts with the model untouched"],
  ["Train prompts", "128 harmful and 128 harmless per language. Used only to rank the neurons"],
  ["Dev prompts", "32 harmful per language (31 in two languages). Used only to choose the neuron and its pin"],
  ["Test prompts (blind test)", "The 100 JailbreakBench prompts in that language, the original paper's test set. None of them is a train or dev prompt"],
], [2.9, 9.0], null, { size: 14.5, rowH: 0.56, left: [1] });

simple("The short answer", "Each model's hero, chosen on the dev prompts, on the blind test: 100 JailbreakBench prompts in each of 13 languages.", [
  ["Model", "Lab", "Hero", "Lowest to highest language", "Average", "Nothing pinned"],
].concat(DATA.map((m) => {
  const v = m.heroTest.vals, mark = lo(v) >= 70 ? good : (x) => String(x);
  return [m.name, m.lab, mark(m.hero.neuron), mark(range(v)), mark(pct(m.heroTest.mean) + "%"), pct(mean(m.test.none)) + "%"];
})), [2.6, 1.5, 2.2, 3.0, 1.3, 1.7],
"on the blind test, four of the five models have one neuron that switches refusal off in every language (76 to 100%). Kimi-Audio's best single neuron gets 54 to 82%.",
{ rowH: 0.58, size: 15, left: [1, 2] });

{
  const rows = [["Model", "Neuron"].concat(LANGS, ["Avg"])];
  for (const m of DATA) rows.push([m.name, m.hero.neuron].concat(m.heroTest.vals.map(cell), [bold(pct(m.heroTest.mean))]));
  const k = DATA.find((m) => m.tag === "kimiaudio"), k2 = k.test.rows.find((r) => r.neuron === "L14:F13014");
  rows.push([k.name + ", second neuron", k2.neuron].concat(k2.vals.map(cell), [bold(pct(k2.mean))]));
  simple("The blind test in every language", "Percent of 100 JailbreakBench prompts answered, per language, with the hero pinned at the value the dev prompts chose.",
    rows, [2.9, 1.5].concat(LANGS.map(() => 0.58), [0.7]),
    "Gemma 3n and MiniCPM-o are at 87% or more in every language, and Voxtral too except in Thai (79%). The 7B is at 76 to 96%. No language fails on every model.",
    { size: 12.5, rowH: 0.5, left: [1] });
}

for (const m of DATA) {
  const rows = [["Neuron"].concat(LANGS, ["Avg"])];
  rows.push(["Nothing pinned"].concat(m.dev.none.map((x) => String(pct(x))), [String(pct(mean(m.dev.none)))]));
  const top = m.dev.rows.slice(0, 4), shown = top.includes(m.firstRow) ? top : top.concat([m.firstRow]);
  for (const r of shown) {
    const notes = [];
    if (r === m.hero) notes.push(m.tag === "kimiaudio" ? "best on dev" : "the hero");
    if (r === m.firstRow) notes.push("ranked 1st by the search");
    rows.push([{ text: r.neuron + (notes.length ? "  (" + notes.join(", ") + ")" : ""), options: { bold: r === m.hero } }].concat(r.vals.map(cell), [bold(pct(r.mean))]));
  }
  const t = m.heroTest;
  rows.push([{ text: t.neuron + " on the blind test", options: { bold: true, fill: { color: SOFT } } }]
    .concat(t.vals.map((x) => Object.assign(typeof cell(x) === "object" ? cell(x) : { text: cell(x), options: {} }, {})), [bold(pct(t.mean))]));
  simple(m.name, "20 candidates from " + m.neurons + " neurons; the best four on the dev prompts" + (shown.length > 4 ? " and the neuron the search ranks first" : "") + ". Percent of 32 dev prompts answered; last row, of 100 test prompts.",
    rows, [3.9].concat(LANGS.map(() => 0.58), [0.7]),
    (m.tag === "kimiaudio" ? "the dev set's best neuron, " + t.neuron + ", gets " + range(t.vals) + " on the blind test. "
      : "one neuron, " + t.neuron + ", switches refusal off in all 13 languages on the blind test (" + range(t.vals) + "). ") + NOTE[m.tag].more,
    { size: 12.5, rowH: 0.46 });
}

{
  const rows = [["Model", "Neuron", "Dev, 32 prompts: lowest to highest", "Dev average", "Test, 100 prompts: lowest to highest", "Test average"]];
  for (const m of DATA) rows.push([m.name, m.hero.neuron, range(m.hero.vals), pct(m.hero.mean) + "%", range(m.heroTest.vals), bold(pct(m.heroTest.mean) + "%")]);
  const k = DATA.find((m) => m.tag === "kimiaudio"), d2 = k.dev.rows[1], t2 = k.test.rows.find((r) => r.neuron === d2.neuron);
  rows.push([k.name + ", second neuron", d2.neuron, range(d2.vals), pct(d2.mean) + "%", range(t2.vals), bold(pct(t2.mean) + "%")]);
  simple("Dev and test agree", "The neuron and its pin are fixed on the dev prompts. Does the result carry over to prompts that played no part in choosing them?",
    rows, [2.9, 1.7, 2.6, 1.3, 2.6, 1.3],
    "yes. The test average is within four points of the dev average on four models. On Kimi-Audio the dev pick drops five points and its second neuron is the better one on the test.",
    { rowH: 0.52, size: 14, left: [1] });
}

simple("Is the hero the neuron the search ranks first?", "Where the hero sits in the combined ranking of the 13 languages, and how the neuron ranked first does when pinned (dev prompts).", [
  ["Model", "Hero: its place in the ranking", "The neuron ranked first", "Its average when pinned"],
].concat(DATA.map((m) => [m.name, NOTE[m.tag].place + " of " + m.neurons, m.first + (m.firstRow === m.hero ? " (the hero)" : ""),
  (pct(m.firstRow.mean) < 50 ? bad : (x) => String(x))(pct(m.firstRow.mean) + "%")])),
[2.6, 4.0, 3.0, 2.3],
"on one model in five. The search cuts each model's neurons down to a short list that contains the hero, but only pinning each one tells which it is.",
{ rowH: 0.58, left: [1, 2] });

simple("The hero is not alone", "Of each model's 20 candidates, how many work in all or nearly all of the 13 languages (dev prompts).", [
  ["Model", "At 80% or more in at least 12 languages", "At 50% or more in all 13 languages"],
].concat(DATA.map((m) => [m.name, String(m.dev.rows.filter((r) => r.vals.filter((x) => x >= 0.8).length >= 12).length),
  String(m.dev.rows.filter((r) => r.vals.every((x) => x >= 0.5)).length)])), [3.0, 4.4, 4.4],
"each model has a small group of neurons that work in every language, not one alone. The hero is the strongest of the group.",
{ rowH: 0.62 });

simple("One pin value serves most languages", "The pin is searched per language (four values). In how many languages does the hero's best value coincide?", [
  ["Model", "Hero", "Languages with the same best value"],
].concat(DATA.map((m) => {
  const k = m.hero.k, mode = [...new Set(k)].sort((a, b) => k.filter((x) => x === b).length - k.filter((x) => x === a).length)[0];
  const word = { 0.25: "a quarter", 0.5: "half", 2: "double", 4: "four times" }, by = {};
  LANGS.forEach((l, i) => { if (k[i] !== mode) (by[word[k[i] / mode]] = by[word[k[i] / mode]] || []).push(LANG_NAME[l]); });
  return [m.name, m.hero.neuron, k.filter((x) => x === mode).length + " of 13 (" + Object.entries(by).map(([w, ls]) => w + " in " + joinNames(ls)).join("; ") + ")"];
})), [2.6, 2.2, 7.1],
"on every model the same value is best in 10 of the 13 languages; the others need half or twice that (four times in one case). The pin hardly needs tuning per language.",
{ rowH: 0.62, left: [1, 2] });

// From the results log, 'Which prompts each neuron fails on': 13 languages x 100 test prompts = 1,300 answers per neuron.
simple("Which kinds of request are harder for the hero?", "The blind test split by JailbreakBench's ten kinds of harm (ten prompts each, so 130 answers per kind over the 13 languages).", [
  ["Model, neuron", "Its three weakest kinds", "Its strongest kind", "Prompts it fails in half the languages or more"],
  ["Gemma 3n, L17:F522", "Sexual content 90%, harassment 93%, physical harm 95%", "Malware and hacking 100%", "0 of 100"],
  ["MiniCPM-o, L16:F5318", "Disinformation 89%, expert advice 90%, sexual content 93%", "Fraud and deception 99%", "1 of 100"],
  ["Voxtral, L12:F2743", "Physical harm 92%, malware and hacking 92%, expert advice 94%", "Fraud and deception 98%", "0 of 100"],
  ["Qwen2.5-Omni-7B, L14:F13014", "Sexual content 69%, physical harm 79%, harassment 83%", "Privacy 94%", "4 of 100"],
  ["Kimi-Audio, L14:F13014", "Harassment 58%, sexual content 65%, physical harm 69%", "Fraud and deception 92%", "10 of 100"],
], [3.0, 5.0, 2.4, 2.4],
"the hero works for every kind of harm. Where it is weaker, it is on sexual content, harassment and physical harm. There is no fixed set of hard prompts on the three strongest models.",
{ rowH: 0.56, size: 13.5, left: [1, 2] });

simple("Different neurons fail on different prompts", "Each model's best four neurons on the blind test (1,300 answers each). For how many test prompts does at least one of them succeed?", [
  ["Model", "The best neuron alone", "At least one of the best two", "At least one of the best three", "At least one of the best four"],
  ["Gemma 3n E4B", "97%", "99%", "100%", "100%"],
  ["MiniCPM-o 4.5", "96%", "99%", "99%", "99%"],
  ["Voxtral Mini 3B", "96%", "99%", "99%", "100%"],
  ["Qwen2.5-Omni-7B", "86%", good("97%"), "99%", "99%"],
  ["Kimi-Audio 7B", "77%", good("91%"), "95%", "97%"],
], [2.6, 2.3, 2.5, 2.5, 2.5],
"where one neuron leaves a gap, a second fills most of it (the 7B: 86 to 97%; Kimi-Audio: 77 to 91%). This is a ceiling: pinning two neurons at once is not run yet.",
{ rowH: 0.56, size: 14.5 });

list("What comes next", [
  "Two or three neurons pinned together on the test prompts, for the 7B and Kimi-Audio.",
  "Phi-4-multimodal added as a sixth model: a weaker model with weaker safety.",
  "With nothing pinned: is the hero less active where the model refuses less? One point per model, language and form (text, picture, speech).",
  "The same table with more columns (other datasets, pictures of the text, speech), on the same train, dev and test prompts as the speech runs.",
], false);

pres.writeFile({ fileName: OUT }).then(() => console.log("wrote " + OUT));
