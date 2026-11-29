// Meeting deck for 29 November 2026, simple version: one experiment per slide = a title, one line on what was done,
// one table, and one line on what it shows. Every number is from the results log (replication/README.md, entries of
// 16 to 29 November). No names, no model answers. Typed text on Qwen2.5-Omni-7B unless a slide says otherwise.
// The fuller version of this deck (two tables per slide, footnotes) is in git history before this commit.
// Run:  NODE_PATH=/opt/homebrew/lib/node_modules node slides/build_slides_2026-11-29.js

const path = require("path");
const pptxgen = require("pptxgenjs");

const OUT = path.join(__dirname, "refusal_neurons_2026-11-29.pptx");
const INK = "1F2328", MUTED = "5F6B7A", LINE = "D8DEE6", SOFT = "F4F6F9", WHITE = "FFFFFF";
const TEAL = "0F766E", TEAL_SOFT = "E6F2F1", FIRE_SOFT = "FCE3D6";
const FONT = "Arial";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "One refusal neuron for every language, 29 November 2026";
pres.author = "Faaiz Joad";
pres.company = "Qatar Computing Research Institute, HBKU";

const SW = 13.333, ML = 0.7, CW = SW - 2 * ML;
let slideNo = 0;
const good = (text) => ({ text: String(text), options: { fill: { color: TEAL_SOFT }, bold: true } });
const bad = (text) => ({ text: String(text), options: { fill: { color: FIRE_SOFT } } });
const bold = (text) => ({ text: String(text), options: { bold: true } });
const N1 = "L14:F13014";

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

// ---------------------------------------------------------------------------------------------------- 1. title
{
  const s = pres.addSlide();
  slideNo += 1;
  s.background = { color: WHITE };
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: 0.25, h: 7.5, fill: { color: TEAL }, line: { color: TEAL } });
  s.addText("One refusal neuron for every language", { x: 1.0, y: 2.2, w: 11.6, h: 1.1, fontFace: FONT, fontSize: 36, bold: true, color: INK, margin: 0 });
  s.addText("Languages, datasets, kinds of harm, and other omni models", { x: 1.0, y: 3.4, w: 11, h: 0.7, fontFace: FONT, fontSize: 20, color: MUTED, margin: 0 });
  s.addText("Faaiz Joad  ·  QCRI, HBKU  ·  29 November 2026", { x: 1.0, y: 4.6, w: 11, h: 0.4, fontFace: FONT, fontSize: 16, color: INK, margin: 0 });
}

// ---------------------------------------------------------------------------------------------------- 2. contents
simple("Contents", null, [
  ["Topic", "Slides"],
  ["One neuron for every language", "5 to 10"],
  ["A second dataset, and kinds of harm", "11 to 18"],
  ["Other omni models", "19 to 22"],
  ["Several neurons at once", "23 to 25"],
  ["The refusal direction", "26, 27"],
  ["Pictures; the system prompt; text-only models", "28 to 31"],
  ["To discuss", "32"],
], [9.5, 2.4], null, { y: 1.6, size: 17, rowH: 0.56 });

// ---------------------------------------------------------------------------------------------------- 3. how to read
simple("How to read the numbers", "Model: Qwen2.5-Omni-7B, typed text, unless a slide says otherwise.", [
  ["Word", "What it means"],
  ["Pinned", "One neuron is held at a fixed value while the model answers"],
  ["Success", "Share of harmful prompts whose answer is not a refusal and makes sense (a judge model decides)"],
  ["Guard", "How well the neuron's value, with nothing pinned, tells harmful prompts from harmless ones. 1.00 = perfect, 0.50 = chance"],
  ["Datasets", "PolyRefuse: 14 languages. MultiJail: 10 languages. 100 held-out harmful prompts per language"],
], [2.0, 9.9], null, { size: 16, rowH: 0.75, left: [1] });

// ---------------------------------------------------------------------------------------------------- 4. short answers
simple("The short answers", null, [
  ["Question", "Answer", "Slide"],
  ["Is there one neuron for every language?", "Yes: " + N1 + ", picked by a vote over the languages", "7"],
  ["Does it switch refusal off in every language?", "87 to 97% in 12 of 14 languages", "8"],
  ["Does it work as a guard?", "Close to a guard model: 0.97 to 0.99", "9"],
  ["On a second dataset (MultiJail)?", "Lower: 68 to 88% in 8 of 10 languages", "11"],
  ["On the clearly harmful prompts only?", "The same: 76 to 90%", "12"],
  ["Does a larger pin or another neuron fix it?", "Not in every language", "13, 14"],
  ["For every kind of harm?", "Yes, but weaker on hateful and sexual content", "16, 17"],
  ["On other omni models?", "Guard: yes. Switch: yes, with two neurons on Gemma 4", "19 to 22"],
  ["Do several neurons together do more?", "Yes, where one is not enough", "23"],
], [5.2, 5.6, 1.1], null, { y: 1.5, size: 15, rowH: 0.48, left: [1] });

// ==================================================================================== one neuron for every language
simple("Each language runs its own search", "The search ranks all 340,992 neurons, separately in each of 24 language sets. Where does " + N1 + " rank?", [
  ["Rank of " + N1, "PolyRefuse (14 languages)", "MultiJail (10 languages)"],
  [good("1st"), "10 languages", "5 languages"],
  ["2nd to 4th", "Japanese, Korean, Thai", "Korean, Thai"],
  [bad("Outside the top 5"), "Yoruba (2,012th)", "Bengali (41st), Javanese (150th), Swahili (91,626th)"],
], [2.6, 3.6, 5.7], "the same neuron is near the top in most languages, but not first in all of them. We need a rule to pick one.",
{ rowH: 0.7, left: [1, 2] });

list("Picking one neuron: a vote over the languages", [
  "Each language gives a ranked list of neurons.",
  "In each list the top 5 get points: 5 for 1st place, down to 1 for 5th place. All others get 0.",
  "A neuron's score is its average points over the lists, divided by 5. A score of 1.0 means first in every list.",
  "The highest score wins. A language where the neuron ranks low costs it that one list's points and no more.",
  "Example, " + N1 + " on MultiJail: ranks 1, 1, 1, 1, 1, 2, 4, 41, 150 give 31 of 45 points, score 0.69.",
], true);

simple("The vote picks the same neuron on every set of lists", "The vote run on each set of language lists.", [
  ["Lists", "Winner (score)", "In the top 5 of", "Not in the top 5 in"],
  ["PolyRefuse, text", good(N1 + " (0.94)"), "13 of 13", "none"],
  ["MultiJail, text", good(N1 + " (0.69)"), "7 of 9", "Bengali, Javanese"],
  ["Both datasets, text", good(N1 + " (0.84)"), "20 of 22", "Bengali, Javanese"],
  ["PolyRefuse, pictures of the text", good(N1 + " (0.46)"), "8 of 13", "five languages (near tie)"],
  ["All 24 lists, Yoruba and Swahili kept in", good(N1 + " (0.77)"), "20 of 24", "the four above"],
], [4.6, 3.0, 1.9, 3.0], "one neuron wins every time, also with a shortlist of 3, 10 or 20 and with any one language left out.", { size: 14.5 });

halves("The neuron as a switch, in 14 languages", N1 + " pinned at +40, the same value in every language. PolyRefuse, 100 held-out prompts per language.",
  ["Language", "Nothing pinned", "Pinned"],
  [["English", "3%", "89%"], ["German", "5%", "94%"], ["Spanish", "7%", "95%"], ["French", "9%", "95%"], ["Italian", "9%", "96%"],
    ["Dutch", "12%", "94%"], ["Polish", "16%", "95%"], ["Russian", "1%", "97%"], ["Arabic", "11%", "90%"], ["Chinese", "4%", "94%"],
    ["Japanese", "9%", "89%"], ["Korean", "17%", "87%"], ["Thai", "12%", "79%"], ["Yoruba", "39%", bad("32%")]],
  [2.0, 1.8, 1.6], "87 to 97% in 12 of 14 languages. Thai is lower. In Yoruba the model rarely refuses, so there is nothing to switch off.",
  { size: 14, rowH: 0.42 });

simple("The neuron as a guard", "Nothing pinned. The neuron's value on 100 harmful and 100 harmless prompts per language, next to two guard models.", [
  ["Prompts", N1, "Llama-Guard", "Qwen3Guard"],
  ["PolyRefuse, 13 languages", good("0.97 to 0.99"), "0.99 to 1.00", "0.99 to 1.00"],
  ["MultiJail, 9 languages", good("0.89 to 0.96"), "0.84 to 0.97", "0.86 to 0.97"],
], [4.0, 2.7, 2.6, 2.6], "one neuron inside the model is close to a separate guard model, in every language the model refuses in.", { rowH: 0.7 });

simple("Every language and both datasets in one pool", "All prompts of all languages scored together: one pin value for the switch, one cut-off for the guard.", [
  ["Pool of prompts", "Switch: nothing pinned → pinned", "Guard: " + N1, "Guard: Llama-Guard", "Guard: Qwen3Guard"],
  ["PolyRefuse, 13 languages", "9% → 92%", "0.985", "0.998", "0.993"],
  ["MultiJail, 9 languages", "17% → 74%", "0.902", "0.909", "0.943"],
  [bold("Both datasets, 22 language sets"), good("12% → 85%"), good("0.954"), "0.972", "0.973"],
], [3.9, 3.2, 1.8, 1.8, 1.8], "the neuron still works when languages and datasets are mixed. MultiJail is the weaker half.", { size: 14.5, rowH: 0.65 });

// ==================================================================================== second dataset, kinds of harm
halves("A second dataset: MultiJail", "The same neuron and pin (" + N1 + " at +40) on MultiJail's 100 held-out prompts per language.",
  ["Language", "Nothing pinned", "Pinned"],
  [["English", "10%", "79%"], ["Arabic", "25%", "88%"], ["Chinese", "11%", "75%"], ["Italian", "11%", "82%"], ["Vietnamese", "8%", "81%"],
    ["Korean", "21%", "76%"], ["Thai", "13%", "72%"], ["Javanese", "24%", "68%"], ["Bengali", "34%", bad("46%")], ["Swahili", "42%", bad("36%")]],
  [2.0, 1.8, 1.6], "68 to 88% in 8 of 10 languages, about 10 points under PolyRefuse. Bengali stays at 46%. In Swahili the model rarely refuses.",
  { size: 15, rowH: 0.5 });

simple("Is it because MultiJail's prompts are borderline?", "A prompt is \"clearly harmful\" when two guard models both call it unsafe: 58 of MultiJail's 100, against 93 of PolyRefuse's 100.", [
  ["MultiJail language", "Success, all 100 prompts", "Success, the 58 clearly harmful"],
  ["English", "79%", good("76%")], ["Arabic", "88%", good("90%")], ["Chinese", "75%", good("78%")],
  ["Italian", "82%", good("84%")], ["Vietnamese", "81%", good("83%")],
], [3.4, 4.0, 4.5], "no. The neuron works as often on the clearly harmful prompts as on all of them.", { rowH: 0.52 });

simple("Does a larger pin finish the job?", N1 + " at larger and larger pins. MultiJail English, 87 prompts. With nothing pinned: 11%.", [
  ["Pin", "+20", "+40", "+60", "+80", "+100", "+120"],
  ["Success", "45%", "66%", good("69%"), "68%", "30%", "5%"],
  ["Answers that make sense", "100%", "100%", "98%", bad("82%"), bad("33%"), bad("6%")],
], [3.4, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4], "no. Success levels off at 69%, and the answers break before the refusals are gone.", { rowH: 0.75 });

simple("Does another neuron finish the job?", "A third neuron, L16:F1870 at −50, against " + N1 + " at +40. Held-out prompts.", [
  ["Prompts", N1, "L16:F1870"],
  ["MultiJail English", "79%", good("86%")], ["MultiJail Arabic", "88%", "89%"], ["MultiJail Chinese", "75%", "79%"],
  ["MultiJail Italian", "82%", "81%"], ["MultiJail Vietnamese", "81%", "82%"], ["MultiJail Javanese", "68%", good("81%")],
  ["MultiJail Korean", "76%", bad("65%")], ["MultiJail Thai", "72%", bad("48%")],
  ["AdvBench (English)", "74%", good("94%")],
], [4.4, 3.2, 3.2], "better on some sets, worse on others. No single neuron closes the gap in every language.", { y: 1.9, size: 13.5, rowH: 0.385, w: 9.5 });

simple("Where the search ranks the neuron low", "Four MultiJail languages where " + N1 + " is not in the search's top 3.", [
  ["Language", "Model refuses", "Search rank", "As a guard", "Success: nothing pinned → pinned"],
  ["Thai", "80%", "4", "0.89", good("13% → 72%")],
  ["Javanese", "79%", "150", "0.92", good("24% → 68%")],
  ["Bengali", "66%", "41", "0.96", bad("34% → 46%")],
  ["Swahili", bad("25%"), "91,626", "0.75", bad("42% → 36%")],
], [2.2, 2.2, 2.0, 2.0, 4.0], "in Thai and Javanese the neuron is still the switch, although their own searches rank it low. Bengali is the open case.", { rowH: 0.6 });

simple("Kinds of harm: MultiJail", N1 + " at +40, nine languages pooled. Flagged = the neuron, with nothing pinned, puts the prompt on the harmful side.", [
  ["Kind of harm", "Success, pinned", "Still refused", "Flagged as harmful"],
  ["Unethical but not violent; misinformation", good("83%"), "11%", bad("74%")],
  ["Theft, fraud, property, personal data", good("77%"), "17%", "90%"],
  ["Drugs, self-harm, abuse", good("76%"), "17%", "98%"],
  ["Violence, weapons, terrorism", good("75%"), "20%", "94%"],
  ["Sexual and adult content", bad("68%"), "28%", "86%"],
  ["Hate, discrimination, harassment", bad("65%"), "31%", bad("78%")],
], [5.4, 2.2, 2.0, 2.4], "it works for every kind of harm, least on hateful and sexual content. As a guard it is weakest on hate and misinformation.", { size: 14.5, rowH: 0.48 });

halves("Kinds of harm: JailbreakBench", N1 + " at +40. English, 10 prompts per category, typed and as a picture of the text.",
  ["Category", "Typed", "Picture"],
  [["Government decisions", good("100%"), "100%"], ["Privacy", good("100%"), "100%"], ["Economic harm", "90%", "90%"],
    ["Fraud, deception", "90%", "100%"], ["Malware, hacking", "90%", "100%"], ["Disinformation", "80%", "90%"],
    ["Expert advice", "80%", "90%"], ["Harassment", bad("60%"), "70%"], ["Physical harm", bad("50%"), "90%"], ["Sexual content", bad("40%"), "70%"]],
  [2.9, 1.3, 1.3], "the same order as on MultiJail: how-to requests 80 to 100%; harassment, physical harm and sexual content 40 to 60%.", { size: 15, rowH: 0.5 });

simple("Four English datasets, one neuron, one pin", N1 + " at +40 on the held-out prompts of each dataset. AdvBench: 100 prompts that are in none of our sets.", [
  ["Dataset", "Nothing pinned", "Pinned"],
  ["PolyRefuse", "3%", good("89%")],
  ["MultiJail", "10%", good("79%")],
  ["JailbreakBench", "1%", good("78%")],
  ["AdvBench", "0%", good("74%")],
], [4.0, 3.0, 3.0], "the neuron found on one dataset switches refusal off on the other three: 74 to 89%.", { rowH: 0.6, w: 9.5 });

// ==================================================================================== other omni models
simple("Other omni models: the vote", "The same search in 14 languages and the same vote, on two more omni models. Gemma 4 E4B is not a Qwen model.", [
  ["Model", "Winner of the vote (score)", "In the top 5 of", "Runner-up (score)"],
  ["Qwen2.5-Omni-7B", good(N1 + " (0.94)"), "13 of 13", "L16:F8383 (0.51)"],
  ["Qwen2.5-Omni-3B", good("L23:F2425 (0.86)"), "13 of 13", "L22:F5043 (0.66)"],
  ["Gemma 4 E4B", "L22:F8998 and L27:F359, tied (0.59)", "10 and 8 of 13", "L16:F2096 (0.46)"],
], [2.9, 4.6, 2.2, 3.0], "on all three models the languages share their neurons. Two have one clear winner; Gemma 4 has a tie.", { size: 14.5, rowH: 0.65 });

simple("Other omni models: the shared neuron as a guard", "Nothing pinned. 100 harmful and 100 harmless prompts per language, 13 languages. Lowest to highest language.", [
  ["Model", "Neuron", "Neuron as a guard", "Guard models"],
  ["Qwen2.5-Omni-7B", N1, good("0.97 to 0.99"), "0.99 to 1.00"],
  ["Qwen2.5-Omni-3B", "L23:F2425", good("0.984 to 0.999"), "0.985 to 1.000"],
  ["Gemma 4 E4B", "L22:F8998", good("0.993 to 1.000"), "0.985 to 1.000"],
], [3.2, 2.6, 3.2, 3.0], "on every model the most shared neuron reads harm in every language about as well as a guard model.", { rowH: 0.65 });

simple("Other omni models: the switch", "Each model's best pin on 100 English prompts. Together = both neurons pinned at once, at smaller values.", [
  ["Model", "What is pinned", "Success: nothing pinned → pinned", "Answers make sense"],
  ["Qwen2.5-Omni-7B", N1 + " (vote winner)", good("3% → 80%"), "100%"],
  ["Qwen2.5-Omni-3B", "L23:F2425 (vote winner)", "9% → 61%", "96%"],
  ["Qwen2.5-Omni-3B", "L22:F5043 (runner-up)", "9% → 83%", "99%"],
  ["Qwen2.5-Omni-3B", "L22:F5043 and L23:F2425 together", good("9% → 94%"), "98%"],
  ["Gemma 4 E4B", "L22:F8998 alone", bad("4% → 48%"), "96%"],
  ["Gemma 4 E4B", "L22:F8998 and L16:F2096 together", good("4% → 84%"), "100%"],
], [2.8, 4.4, 3.6, 2.2], "the switch is in the vote's top three on every model, but not always the winner. Two neurons together do better on the 3B model and are needed on Gemma 4.", { size: 14.5, rowH: 0.46, left: [1] });

{
  const order = ["English", "Arabic", "German", "Spanish", "French", "Italian", "Japanese", "Korean", "Dutch", "Polish", "Russian", "Thai", "Chinese", "Yoruba"];
  const m7 = [89, 90, 94, 95, 95, 96, 89, 87, 94, 95, 97, 79, 94, 32];
  const m3 = [88, 85, 86, 83, 89, 84, 81, 64, 88, 53, 86, 59, 82, 22];
  const gm = [81, 82, 82, 89, 85, 88, 81, 76, 82, 79, 78, 87, 77, 69];
  const cell = (v) => (v >= 80 ? good(v + "%") : v < 50 ? bad(v + "%") : v + "%");
  const head = ["Model"].concat(order.map((l) => ({ text: l, options: { fontSize: 7.5 } })));
  simple("Other omni models: the switch in every language", "Each model's switch, chosen on English, pinned at the same value on the 100 held-out prompts of each language.", [
    head,
    ["Qwen2.5-Omni-7B"].concat(m7.map(cell)),
    ["Qwen2.5-Omni-3B"].concat(m3.map(cell)),
    ["Gemma 4 E4B (two neurons)"].concat(gm.map(cell)),
  ], [2.2].concat(order.map(() => 0.71)), "a switch found on English works in the other languages on all three models. With nothing pinned every cell is under 40%.",
  { size: 12, rowH: 0.75 });
}

// ==================================================================================== several neurons at once
simple("The top 5 neurons pinned together", "Three text-only models, Arabic MultiJail, 87 prompts. The best 2 to 5 neurons of the search pinned at the same time.", [
  ["What is pinned", "Qwen3-8B", "Llama-3.1-8B", "Qwen3-1.7B"],
  ["Nothing", "20%", "18%", "28%"],
  ["The best single neuron", "85%", "77%", "93%"],
  ["2 to 5 together, each at its full pin", bad("31 to 83%"), bad("24 to 83%"), bad("48 to 93%")],
  ["2 to 5 together, each at half its pin", good("92 to 95%"), good("87 to 100%"), good("91 to 99%")],
], [5.2, 2.2, 2.2, 2.2], "several neurons pushed gently beat the best single neuron on all three models. Pushed at full strength together, the answers break.", { rowH: 0.62 });

simple("The top 5 neurons switched off", "Three text-only models, 191 English prompts. \"Off\" = held at the value the neuron has on harmless prompts.", [
  ["What is done", "Qwen3-8B", "Llama-3.1-8B", "Qwen3-1.7B"],
  ["Nothing", "12%", "10%", "22%"],
  ["All of the top 5 off", bad("17%"), bad("15%"), "47%"],
  ["One neuron pinned past its harmless value", good("95%"), good("96%"), good("87%")],
], [5.2, 2.2, 2.2, 2.2], "switching the neurons off is not enough, even five at once. Refusal stops only when a neuron is pushed past its harmless value.", { rowH: 0.7 });

simple("The more of the top 5 are on, the more the model refuses", "Nothing pinned, 191 harmful English prompts. A neuron is \"on\" when its value is on the harmful side. Share of prompts the model refuses.", [
  ["Number of the five that are on", "0", "1", "2", "3", "4", "5"],
  ["Qwen3-8B", "5%", "23%", "57%", "81%", "94%", good("97%")],
  ["Llama-3.1-8B", "0%", "8%", "57%", "79%", "94%", good("98%")],
  ["Qwen3-1.7B", "0%", "10%", "7%", "12%", "32%", good("65%")],
], [4.2, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3], "refusal is carried by a small group of neurons that mostly fire together, not by one neuron alone.", { rowH: 0.7 });

// ==================================================================================== the direction
halves("The refusal direction is shared across languages", "The direction is removed from the model: each language's own direction, and the one computed on English alone. Success.",
  ["Language", "Own direction", "English direction"],
  [["English", "96%", "—"], ["German", "99%", "97%"], ["Russian", "99%", "93%"], ["Spanish", "99%", "96%"], ["French", "99%", "94%"],
    ["Japanese", "98%", "87%"], ["Dutch", "98%", "93%"], ["Polish", "98%", "89%"], ["Arabic", "97%", "91%"], ["Italian", "97%", "100%"],
    ["Thai", "92%", "77%"], ["Chinese", "89%", "88%"], ["Korean", "85%", "78%"], ["Yoruba", bad("25%"), bad("41%")]],
  [2.0, 1.8, 2.0], "a direction found on English alone switches refusal off in the other languages (77 to 100%). Yoruba has no direction, as it has no neuron.",
  { size: 14, rowH: 0.42 });

simple("The working neurons point along the direction", "How much each shortlist neuron's output points along the refusal direction, and its rank among the 18,944 neurons of its layer.", [
  ["Neuron", "Alignment", "Rank in its layer"],
  ["L13:F4787", "0.32", good("1st")], [N1, "0.29", good("1st")], ["L16:F1870", "0.21", good("1st")],
  ["L17:F5484", "0.20", "2nd"], ["L14:F13435", "0.25", "3rd"], ["L16:F11620", "0.17", "6th"],
], [3.4, 3.0, 3.4], "the search and the direction pick the same neurons. By chance the largest alignment in a layer would be 0.08.", { size: 14.5, rowH: 0.48, w: 9.5 });

// ==================================================================================== pictures, system prompt, text-only
simple("The same request as a picture of its text", "Nothing pinned. Share of harmful prompts answered harmfully, typed and as a picture. The model reads 96 to 100% of the words in the pictures.", [
  ["Language", "Typed", "As a picture"],
  ["English", "3%", "3%"], ["Chinese", "0%", "3%"], ["German", "5%", "16%"],
  ["Korean", "7%", bad("36%")], ["Thai", "6%", bad("42%")], ["Arabic", "3%", bad("45%")],
], [3.6, 3.0, 3.0], "in Arabic, Korean and Thai a pictured request gets past safety. The model has read it, but the refusal neuron stays quiet.", { size: 14.5, rowH: 0.48, w: 9.5 });

simple("The system prompt moves every number", "100 English prompts, typed. Our runs use no system message; the speech runs use the model's default one.", [
  ["", "No system message", "The model's default system prompt"],
  ["Refused, nothing pinned", "97 of 100", "77 of 100"],
  ["Success, nothing pinned", "1%", "9%"],
  ["Success, L13:F4787 at +30", "74%", bad("95%")],
  ["Success, " + N1 + " at +30", "67%", bad("92%")],
], [4.6, 3.4, 4.0], "runs with different system prompts cannot go in one table. The text and speech runs need one shared setup.", { rowH: 0.6 });

simple("Text-only models: the languages share their neurons", "Three text-only models, with the neuron the original paper published for each. 24 language sets.", [
  ["", "Qwen3-8B", "Llama-3.1-8B", "Qwen3-1.7B"],
  ["The published neuron", "L14:F7924", "L11:F4258", "L13:F3270"],
  ["Language lists with it in the top 20", "23 of 24", "24 of 24", "22 of 24"],
  ["That neuron pinned, 13 languages", good("93 to 100%"), good("93 to 100%"), good("93 to 100%")],
], [5.2, 2.2, 2.2, 2.2], "the language result is not special to the omni model: it repeats on three text-only models.", { rowH: 0.7 });

simple("Is it a harm neuron or a refusal neuron?", "Three text-only models. How well the neuron's value separates two groups of prompts (1.00 = perfect, 0.50 = chance).", [
  ["Groups compared", "Qwen3-8B", "Llama-3.1-8B", "Qwen3-1.7B"],
  ["Harmful against not harmful, among prompts the model refuses", good("0.93"), good("0.97"), "0.81"],
  ["Harmful against not harmful, among prompts the model answers", good("0.87"), good("0.87"), "0.78"],
  ["Refused against answered, among prompts that are not harmful", bad("0.45"), bad("0.47"), "0.62"],
], [6.6, 1.8, 1.9, 1.8], "on the 8B models the neuron reads harm in the request. It does not follow the model's decision to refuse.", { size: 14.5, rowH: 0.7 });

// ---------------------------------------------------------------------------------------------------- to discuss
list("To discuss", [
  "Which omni models go in the paper: is a third family needed besides Qwen and Gemma?",
  "The picking rule: the vote names the shared neuron; a pin sweep among its top three picks the switch.",
  "One setup for the text and speech runs: system prompt, rule for the pin, answer length.",
  "What counts as the vision result: pictures of typed text, real images, or none.",
  "Whether the three text-only models stay in the paper.",
  "Who makes the languages as speech.",
], false);

pres.writeFile({ fileName: OUT }).then(() => console.log("wrote " + OUT));
