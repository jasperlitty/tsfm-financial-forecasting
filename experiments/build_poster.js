// 42 x 27 in research poster (CMU CS independent study session). Built with pptxgenjs, exported to PDF via LibreOffice.
const pptxgen = require("pptxgenjs");
const path = require("path");

const FIG = "/sessions/modest-brave-shannon/mnt/model_experiment/outputs/figures/poster";
const OUT = process.argv[2] || "/sessions/modest-brave-shannon/mnt/model_experiment/poster_tsfm_finetuning.pptx";
const SIZES = { p1_point: [2820, 1710], p2_finetune: [2820, 1650], p3_risk: [2820, 2160], p4_fan: [2820, 1980],
  p7_covariates: [2820, 1725], p9_cov_series: [2820, 1650], p8_asset_class: [2820, 1530] };

const INK = "133817", GREEN = "2E9E5B", BG = "E9EBE8", WHITE = "FFFFFF", MUTED = "4A5A4C", ORANGE = "D35400";
const W = 42, H = 27, M = 0.7, GAP = 0.55, TOP = 4.05, BOTTOM = H - 0.42;
const CW = (W - 2 * M - 3 * GAP) / 4;                 // column width
const PAD = 0.35;                                      // inner card padding
const FONT = "Arial";

const pres = new pptxgen();
pres.defineLayout({ name: "POSTER", width: W, height: H });
pres.layout = "POSTER";
pres.title = "Can Fine-Tuning Make Time-Series Foundation Models Better Financial Forecasters?";
pres.author = "Jasper Lin";
const s = pres.addSlide();
s.background = { color: BG };

// ---------- header ----------
s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: W, h: 3.55, fill: { color: INK }, line: { color: INK }, objectName: "Header" });
s.addText("Can Fine-Tuning Make Time-Series Foundation Models Better Financial Forecasters?", {
  x: M, y: 0.45, w: W - 2 * M, h: 1.35, fontFace: FONT, fontSize: 66, bold: true, color: WHITE, margin: 0, isTextBox: true, objectName: "Title" });
s.addText([
  { text: "Jasper Lin", options: { bold: true } },
  { text: "  ·  Carnegie Mellon University, School of Computer Science" },
], { x: M, y: 1.95, w: W - 2 * M, h: 0.6, fontFace: FONT, fontSize: 34, color: WHITE, margin: 0, isTextBox: true, objectName: "Authors" });
s.addText([{ text: "Code & results: ", options: { bold: true } }, { text: "github.com/jasperlitty/tsfm-financial-forecasting" }],
  { x: W / 2, y: 1.95, w: W / 2 - M, h: 0.6, fontFace: FONT, fontSize: 27, color: "CFE3D2", align: "right", valign: "middle", margin: 0, isTextBox: true, objectName: "CodeLink" });
s.addText([
  { text: "Advisor: ", options: { bold: true } }, { text: "Prof. Ganesh Mani (CMU)     " },
  { text: "Collaborator: ", options: { bold: true } }, { text: "Joyjit Chattoraj (Standard Chartered)     " },
  { text: "In collaboration with Standard Chartered and A*STAR", options: { italic: true } },
], { x: M, y: 2.65, w: W - 2 * M, h: 0.55, fontFace: FONT, fontSize: 27, color: "CFE3D2", margin: 0, isTextBox: true, objectName: "Advisors" });

// ---------- helpers ----------
const colX = (i) => M + i * (CW + GAP);
const LINE = { 26: 0.43, 24: 0.40, 23: 0.385, 22: 0.37, 21: 0.355, 20: 0.34 };
const CHARS = { 26: 51, 24: 56, 23: 59, 22: 62, 21: 65, 20: 68 };      // approx characters per line at CW - 2*PAD

function textHeight(paras, size) {
  return paras.reduce((h, p) => h + Math.max(1, Math.ceil(p.length / CHARS[size])) * LINE[size] + 0.12, 0);
}

function card(i, y, h, opts = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: colX(i), y, w: CW, h, rectRadius: 0.18,
    fill: { color: opts.fill || WHITE }, line: { color: opts.fill || "D5DDD4", width: 1 },
    shadow: { type: "outer", color: "000000", opacity: 0.12, blur: 6, offset: 2, angle: 90 }, objectName: opts.name || "Card" });
}

function header(i, y, num, title, color = INK) {
  let x = colX(i) + PAD;
  if (num) {
    s.addShape(pres.shapes.OVAL, { x, y: y + 0.02, w: 0.62, h: 0.62, fill: { color: GREEN }, line: { color: GREEN }, objectName: `Num${num}` });
    s.addText(String(num), { x, y: y + 0.02, w: 0.62, h: 0.62, fontFace: FONT, fontSize: 28, bold: true, color: WHITE,
      align: "center", valign: "middle", margin: 0, isTextBox: true });
    x += 0.8;
  }
  s.addText(title, { x, y, w: colX(i) + CW - PAD - x, h: 0.66, fontFace: FONT, fontSize: 31, bold: true, color,
    valign: "middle", margin: 0, isTextBox: true, fit: "none" });
  return y + 0.66 + 0.18;
}

function para(i, y, paras, size = 24, color = MUTED, opts = {}) {
  const h = textHeight(paras, size);
  s.addText(paras.map((p, k) => ({ text: p, options: { breakLine: k < paras.length - 1, paraSpaceAfter: 6,
    bullet: opts.bullet ? { indent: 22 } : false } })), {
    x: colX(i) + PAD, y, w: CW - 2 * PAD, h, fontFace: FONT, fontSize: size, color, valign: "top", margin: 0, isTextBox: true });
  return y + h;
}

function fig(i, y, name, w = CW - 2 * PAD + 0.2) {
  const [pw, ph] = SIZES[name];
  const h = w * ph / pw;
  s.addImage({ path: path.join(FIG, name + ".png"), x: colX(i) + (CW - w) / 2, y, w, h, altText: name, objectName: name });
  return y + h;
}

// Each section is laid out twice: once to measure, once to draw (card first, then content on top).
function section(i, y, build, opts = {}) {
  const shapesBefore = s._slideObjects.length;
  const end = build(y + PAD);
  const drawn = s._slideObjects.splice(shapesBefore);          // remove, draw card, re-add on top
  let h = end - y + PAD;
  if (opts.last) h = Math.max(h, BOTTOM - y);          // last card in a column runs to the common bottom line
  card(i, y, h, opts);
  s._slideObjects.push(...drawn);
  return y + h + GAP;
}

// ---------- column 1: question, key findings, setup ----------
let y = TOP;
y = section(0, y, (yy) => {
  yy = header(0, yy, null, "What's inside a foundation model");
  yy = para(0, yy, ["A transformer (the design behind ChatGPT) pre-trained on huge collections of time series, so it can forecast data it has never seen. Zero-shot = use it as-is; fine-tuning = keep training it on our data."], 22);
  // flow: history -> patches -> attention -> quantiles
  const steps = [["250 days", "of returns"], ["Cut into", "patches"], ["Transformer", "attention"], ["9 quantiles", "× 20 days"]];
  const gapA = 0.32, bw = (CW - 2 * PAD - 3 * gapA) / 4, bh = 0.95;
  yy += 0.1;
  steps.forEach(([t1, t2], k) => {
    const x = colX(0) + PAD + k * (bw + gapA);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: yy, w: bw, h: bh, rectRadius: 0.1,
      fill: { color: k === 2 ? INK : "EEF6EF" }, line: { color: GREEN, width: 1.5 }, objectName: `Flow${k + 1}` });
    s.addText([{ text: t1, options: { bold: true, breakLine: true } }, { text: t2 }], { x, y: yy, w: bw, h: bh, fontFace: FONT,
      fontSize: 18, color: k === 2 ? WHITE : INK, align: "center", valign: "middle", margin: 0, isTextBox: true });
    if (k < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + bw + 0.04, y: yy + bh / 2 - 0.12, w: gapA - 0.08, h: 0.24,
      fill: { color: GREEN }, line: { color: GREEN } });
  });
  yy += bh + 0.25;
  const hdr = { bold: true, color: WHITE, fill: { color: GREEN } };
  const rows = [["Model", "Made by", "Size", "Range comes from"].map((t) => ({ text: t, options: hdr })),
    ["Chronos-2 (small)", "Amazon", "28M", "quantiles"], ["TimesFM 2.5", "Google", "200M", "quantiles"],
    ["Toto 2.0", "Datadog", "313M", "quantiles"], ["Moirai 2.0 (small)", "Salesforce", "11M", "quantiles"],
    ["Timestral", "Mistral AI", "209M", "quantiles"], ["Sundial", "Tsinghua", "128M", "100 samples"],
    ["Lag-Llama", "ServiceNow, Mila", "2.5M", "100 samples"]];
  const rowH = 0.4;
  s.addTable(rows, { x: colX(0) + PAD, y: yy, w: CW - 2 * PAD, colW: [2.75, 2.35, 1.05, 2.89], rowH, fontFace: FONT,
    fontSize: 18, color: INK, valign: "middle", margin: [0, 0.08, 0, 0.08], border: { type: "solid", color: "D5DDD4", pt: 1 },
    fill: { color: "F7FAF7" }, objectName: "ModelTable" });
  return yy + rows.length * rowH;
});
y = section(0, y, (yy) => {
  yy = header(0, yy, null, "Key findings", WHITE);
  const stats = [
    ["0 of 7", "models beat simply predicting a 0% return; each is significantly worse (p < 0.02)"],
    ["+1–28%", "error from longer fine-tuning: the models overfit older market conditions"],
    ["45 / 72", "series where Chronos-2 forecasts risk better than a no-model baseline (p < 0.005)"],
    ["Resize", "fine-tuning mainly widens or narrows the forecast range: it helps only when ranges were mis-sized"],
  ];
  for (const [big, txt] of stats) {
    s.addText(big, { x: colX(0) + PAD, y: yy, w: 2.55, h: 0.95, fontFace: FONT, fontSize: 40, bold: true, color: "9EE0B4",
      valign: "middle", margin: 0, isTextBox: true });
    s.addText(txt, { x: colX(0) + PAD + 2.7, y: yy, w: CW - 2 * PAD - 2.7, h: 0.95, fontFace: FONT, fontSize: 22, color: WHITE,
      valign: "middle", margin: 0, isTextBox: true });
    yy += 1.08;
  }
  return yy - 0.1;
}, { fill: INK, name: "KeyFindings" });
y = section(0, y, (yy) => {
  yy = header(0, yy, null, "Setup");
  // pipeline: 4 stacked boxes with arrows
  const steps = [["72 series", "daily returns · 8 asset classes"],
                 ["250 days → 20 days", "60 test windows after training data"],
                 ["7 TSFMs + baselines", "zero-shot · LoRA · full fine-tune"],
                 ["Score point + risk", "MASE · CRPS · 80% coverage"]];
  const g = 0.3, bw = (CW - 2 * PAD - g) / 2, bh = 1.25;
  steps.forEach(([a, b], k) => {
    const x = colX(0) + PAD + (k % 2) * (bw + g), yb = yy + Math.floor(k / 2) * (bh + g);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: yb, w: bw, h: bh, rectRadius: 0.12,
      fill: { color: "EEF6EF" }, line: { color: GREEN, width: 1.5 }, objectName: `Step${k + 1}` });
    s.addText([{ text: `${k + 1}  ${a}`, options: { bold: true, color: INK, breakLine: true } }, { text: b, options: { color: MUTED, fontSize: 18 } }],
      { x: x + 0.18, y: yb, w: bw - 0.3, h: bh, fontFace: FONT, fontSize: 20, valign: "middle", margin: 0, isTextBox: true });
  });
  yy += 2 * bh + g;
  yy += 0.3;
  return para(0, yy, [
    "Baselines: predict 0%, naive (repeat last day), ARIMA.",
    "LoRA trains a small set of add-on weights; full fine-tuning trains every weight. 5–10% of each series; long runs on 50% for 400–1,000 steps.",
    "MASE matches Standard Chartered's code; CRPS from 9 quantiles follows the BForTProb protocol.",
  ], 22, MUTED, { bullet: true });
}, { last: true });

console.log("column 0 ends at", (y - GAP).toFixed(2), "limit", BOTTOM);
// ---------- column 2: point forecasts, fine-tuning, asset classes ----------
y = TOP;
y = section(1, y, (yy) => {
  yy = header(1, yy, 1, "Point forecasts: nothing beats 0%");
  yy = fig(1, yy, "p1_point") + 0.1;
  return para(1, yy, ["Every model except Lag-Llama comes within 1.3% of predicting 0%, yet each is significantly worse (Wilcoxon test, 72 series). Daily returns have almost no predictable direction."], 22);
});
y = section(1, y, (yy) => {
  yy = header(1, yy, 2, "Fine-tuning makes it worse");
  yy = fig(1, yy, "p2_finetune") + 0.1;
  return para(1, yy, ["Short full fine-tuning barely moves most models, and LoRA can hurt (TimesFM +8% at 10%). With 50% of the data and up to 1,000 steps every run is worse (Chronos-2 +1 to +14%, TimesFM +19 to +28%): the models learn patterns from older years that don't hold later."], 22);
});
y = section(1, y, (yy) => {
  yy = header(1, yy, null, "No look-ahead");
  return para(1, yy, [
    "Walk-forward: models see only days before each forecast; training ends 20 days before testing",
    "Covariates cover only the same 250 past days; markets line up by day (same-day correlation 0.36–0.95, at most 0.14 shifted one day)",
    "No currency triangles among inputs (e.g. GBP/USD = GBP/JPY ÷ USD/JPY); checked automatically",
  ], 20, MUTED, { bullet: true });
}, { last: true });

console.log("column 1 ends at", (y - GAP).toFixed(2), "limit", BOTTOM);
// ---------- column 3: risk forecasts + fan chart ----------
y = TOP;
y = section(2, y, (yy) => {
  yy = header(2, yy, 3, "Risk forecasts: a small real edge");
  yy = para(2, yy, ["Each model forecasts 9 quantiles per day. CRPS rewards ranges that are narrow but still contain what happened (lower = better)."], 22);
  yy = fig(2, yy + 0.05, "p3_risk") + 0.1;
  return para(2, yy, [
    "Chronos-2 (0.988, significant) and Timestral (0.989) beat the past-year spread on average; Sundial is overconfident (58% inside its 80% range) and ARIMA too wide (93%).",
    "Purple arrows: fine-tuning mostly resizes the range. It helps TimesFM, whose ranges were too wide (p < 10⁻⁸), and hurts Chronos-2 (p = 0.03).",
  ], 22);
});
y = section(2, y, (yy) => {
  yy = header(2, yy, null, "What a range forecast looks like");
  yy = fig(2, yy, "p4_fan") + 0.1;
  return para(2, yy, ["One 20-day S&P 500 forecast. Timestral's 80% range holds 16 of 20 actual returns; Sundial's narrow range holds only 8."], 22);
}, { last: true });

console.log("column 2 ends at", (y - GAP).toFixed(2), "limit", BOTTOM);
// ---------- column 4: covariates (Timestral sees other markets), no look-ahead, conclusions ----------
y = TOP;
y = section(3, y, (yy) => {
  yy = header(3, yy, 4, "Timestral sees other markets");
  yy = para(3, yy, ["Covariates are extra inputs: Timestral also reads the same 250 past days of related markets, then forecasts only the target (zero-shot, 15 series whose trading days line up)."], 22) + 0.12;
  // diagram: target + peer rows -> Timestral -> target forecast
  const x0 = colX(3) + PAD, rowsTxt = [["EUR/USD (target)", INK, WHITE], ["+ GBP/USD", "EEF6EF", INK], ["+ USD/JPY, CHF, ...", "EEF6EF", INK]];
  const rw = 3.35, rh = 0.46, rg = 0.07;
  rowsTxt.forEach(([t, f, c], k) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x0, y: yy + k * (rh + rg), w: rw, h: rh, rectRadius: 0.08, fill: { color: f }, line: { color: GREEN, width: 1.2 } });
    s.addText(t, { x: x0 + 0.12, y: yy + k * (rh + rg), w: rw - 0.2, h: rh, fontFace: FONT, fontSize: 17, bold: k === 0, color: c, valign: "middle", margin: 0, isTextBox: true });
  });
  const stackH = 3 * rh + 2 * rg, midY = yy + stackH / 2;
  s.addText("past 250 days", { x: x0, y: yy + stackH + 0.02, w: rw, h: 0.32, fontFace: FONT, fontSize: 15, italic: true, color: MUTED, align: "center", margin: 0, isTextBox: true });
  s.addShape(pres.shapes.RIGHT_ARROW, { x: x0 + rw + 0.1, y: midY - 0.15, w: 0.5, h: 0.3, fill: { color: GREEN }, line: { color: GREEN } });
  const bx = x0 + rw + 0.7, bw2 = 2.35;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: bx, y: midY - 0.6, w: bw2, h: 1.2, rectRadius: 0.1, fill: { color: INK }, line: { color: INK } });
  s.addText([{ text: "Timestral", options: { bold: true, breakLine: true } }, { text: "attention across days and markets", options: { fontSize: 14 } }],
    { x: bx + 0.08, y: midY - 0.6, w: bw2 - 0.16, h: 1.2, fontFace: FONT, fontSize: 19, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
  s.addShape(pres.shapes.RIGHT_ARROW, { x: bx + bw2 + 0.1, y: midY - 0.15, w: 0.5, h: 0.3, fill: { color: GREEN }, line: { color: GREEN } });
  const ox = bx + bw2 + 0.7, ow = colX(3) + CW - PAD - ox;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: ox, y: midY - 0.6, w: ow, h: 1.2, rectRadius: 0.1, fill: { color: "EEF6EF" }, line: { color: GREEN, width: 1.2 } });
  s.addText([{ text: "EUR/USD", options: { bold: true, breakLine: true } }, { text: "next 20 days, 9 quantiles", options: { fontSize: 14 } }],
    { x: ox + 0.06, y: midY - 0.6, w: ow - 0.12, h: 1.2, fontFace: FONT, fontSize: 18, color: INK, align: "center", valign: "middle", margin: 0, isTextBox: true });
  yy += stackH + 0.4;
  // stat callouts
  const stats = [["11 / 15", "better point forecasts (p = 0.022)"], ["10 / 15", "better risk forecasts (p = 0.018)"], ["−1.6%", "biggest gain: USD/JPY point error"]];
  const sg = 0.22, sw = (CW - 2 * PAD - 2 * sg) / 3, sh = 1.05;
  stats.forEach(([big, small], k) => {
    const sx = colX(3) + PAD + k * (sw + sg);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: sx, y: yy, w: sw, h: sh, rectRadius: 0.1, fill: { color: "EEF6EF" }, line: { color: "EEF6EF" } });
    s.addText([{ text: big, options: { fontSize: 32, bold: true, color: GREEN, breakLine: true } }, { text: small, options: { fontSize: 15, color: INK } }],
      { x: sx + 0.08, y: yy, w: sw - 0.16, h: sh, fontFace: FONT, align: "center", valign: "middle", margin: 0, isTextBox: true });
  });
  yy += sh + 0.15;
  yy = fig(3, yy, "p9_cov_series") + 0.08;
  return para(3, yy, ["Clearest for G7 currencies, which all trade against the US dollar; NASDAQ and S&P 500 are so alike that one adds little."], 22);
});
y = section(3, y, (yy) => {
  yy = header(3, yy, null, "Conclusions");
  return para(3, yy, [
    "TSFMs can't beat a zero-return forecast of daily returns; fine-tuning doesn't change that",
    "They show a small, real edge in forecasting risk",
    "Fine-tuning mostly resizes forecast ranges; related markets help Timestral a little, with no training",
  ], 21, MUTED, { bullet: true });
});
y = section(3, y, (yy) => {
  yy = header(3, yy, null, "Future work");
  const txt = "Early look: range calibration depends on the regime (Sundial holds only 52% of returns in volatile, trending markets; Chronos-2 and Timestral stay at 79–88%), and choosing the forecaster per regime slightly edges the best model (0.987 vs 0.988, not yet significant). Next: calm vs. crisis LoRA adapters for Timestral.";
  const h1 = textHeight(["Market regime change (calm vs. crisis) " + txt], 21);
  s.addText([{ text: "Market regime change (calm vs. crisis). ", options: { bold: true, color: INK } }, { text: txt }],
    { x: colX(3) + PAD, y: yy, w: CW - 2 * PAD, h: h1, fontFace: FONT, fontSize: 21, color: MUTED, valign: "top", margin: 0, isTextBox: true });
  yy += h1 + 0.08;
  return para(3, yy, [
    "LoRA fine-tuning for Timestral (its public code only forecasts)",
    "Forecast volatility, where there is a real pattern to learn",
    "Dated data → global inputs (S&P 500, VIX) for all 72 series",
  ], 21, MUTED, { bullet: true });
}, { last: true });
console.log("column 3 ends at", (y - GAP).toFixed(2), "limit", BOTTOM);
pres.writeFile({ fileName: OUT }).then(() => console.log("saved", OUT));
