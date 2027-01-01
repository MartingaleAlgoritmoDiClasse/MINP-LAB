import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import vm from "node:vm";

function loadAppFunctions() {
  const appPath = path.resolve(import.meta.dirname, "..", "static", "app.js");
  const source = fs.readFileSync(appPath, "utf8");

  const makeEl = () => ({
    value: "0",
    textContent: "",
    title: "",
    className: "",
    hidden: false,
    disabled: false,
    style: {},
    firstChild: null,
    addEventListener() {},
    appendChild() {},
    removeChild() {},
  });

  const context = {
    document: {
      getElementById: () => makeEl(),
      createElement: () => makeEl(),
      createTextNode: (text) => ({ textContent: text }),
    },
    window: { innerWidth: 1280, innerHeight: 720 },
    fetch: () => Promise.resolve({ ok: false, json: async () => ({}) }),
    setInterval,
    clearInterval,
    console,
    Math,
    JSON,
    Set,
    Promise,
    parseFloat,
    parseInt,
    encodeURIComponent,
  };

  vm.createContext(context);
  vm.runInContext(source, context, { filename: appPath });
  return {
    evaluateDistribution: context.evaluateDistribution,
    analyzeStep: context.analyzeStep,
    tokenToPromptText: context.tokenToPromptText,
  };
}

const { evaluateDistribution } = loadAppFunctions();

test("temperature 0 puts all mass on first token", () => {
  const tokens = [
    { token: "a", prob: 0.6, logprob: Math.log(0.6) },
    { token: "b", prob: 0.4, logprob: Math.log(0.4) },
  ];
  const res = evaluateDistribution(tokens, 0, 0, 1.0, 0.05, 0.0, 0.1);
  assert.equal(res.items[0].sProb, 1);
  assert.equal(res.items[1].sProb, 0);
  assert.equal(res.items[0].kept, true);
  assert.equal(res.items[1].kept, false);
  assert.equal(res.items[1].reason, "MIN-P");
  assert.ok(Math.abs(res.entropy) < 1e-9);
  assert.ok(Math.abs(res.logPerplexity) < 1e-9);
});

test("uniform 4-token distribution has entropy 2 bits and log perplexity 2*ln(2)", () => {
  const lp = Math.log(0.25);
  const tokens = [
    { token: "a", prob: 0.25, logprob: lp },
    { token: "b", prob: 0.25, logprob: lp },
    { token: "c", prob: 0.25, logprob: lp },
    { token: "d", prob: 0.25, logprob: lp },
  ];
  const res = evaluateDistribution(tokens, 1.0, 0, 1.0, 0.0, 0.0, 0.1);
  assert.ok(Math.abs(res.entropy - 2) < 1e-9);
  assert.ok(Math.abs(res.logPerplexity - 2 * Math.LN2) < 1e-9);
});

test("temperature scaling keeps probabilities normalized", () => {
  const tokens = [
    { token: "a", prob: 0.7, logprob: Math.log(0.7) },
    { token: "b", prob: 0.2, logprob: Math.log(0.2) },
    { token: "c", prob: 0.1, logprob: Math.log(0.1) },
  ];
  const res = evaluateDistribution(tokens, 0.5, 0, 1.0, 0.0, 0.0, 0.1);
  const sum = res.items.reduce((acc, item) => acc + item.sProb, 0);
  assert.ok(Math.abs(sum - 1) < 1e-9);
  assert.ok(res.items[0].sProb > 0.7);
});

test("top_k, top_p and min_p reasons are assigned correctly", () => {
  const tokens = [
    { token: "a", prob: 0.5, logprob: Math.log(0.5) },
    { token: "b", prob: 0.3, logprob: Math.log(0.3) },
    { token: "c", prob: 0.15, logprob: Math.log(0.15) },
    { token: "d", prob: 0.05, logprob: Math.log(0.05) },
  ];

  // min_p = 0.2 -> cutoff = 0.2 * 0.5 = 0.1 -> "d" pruned by MIN-P
  const byMinP = evaluateDistribution(tokens, 1.0, 0, 1.0, 0.2, 0.0, 0.1);
  assert.equal(byMinP.items[3].kept, false);
  assert.equal(byMinP.items[3].reason, "MIN-P");

  // top_k = 2 -> "c" pruned by TOP-K
  const byTopK = evaluateDistribution(tokens, 1.0, 2, 1.0, 0.0, 0.0, 0.1);
  assert.equal(byTopK.items[2].kept, false);
  assert.equal(byTopK.items[2].reason, "TOP-K");

  // top_p = 0.6 -> "a" (0.5) kept, "b" (cum=0.5 < 0.6) kept, "c" (cum=0.8 >= 0.6) pruned by TOP-P
  const byTopP = evaluateDistribution(tokens, 1.0, 0, 0.6, 0.0, 0.0, 0.1);
  assert.equal(byTopP.items[0].kept, true);
  assert.equal(byTopP.items[1].kept, true);
  assert.equal(byTopP.items[2].kept, false);
  assert.equal(byTopP.items[2].reason, "TOP-P");
});

test("XTC preview excludes all above-threshold tokens except the last one", () => {
  const tokens = [
    { token: "a", prob: 0.5, logprob: Math.log(0.5) },
    { token: "b", prob: 0.3, logprob: Math.log(0.3) },
    { token: "c", prob: 0.15, logprob: Math.log(0.15) },
    { token: "d", prob: 0.05, logprob: Math.log(0.05) },
  ];
  const res = evaluateDistribution(tokens, 1.0, 0, 1.0, 0.0, 0.5, 0.2);
  assert.equal(res.items[0].kept, false);
  assert.equal(res.items[0].xtcCut, true);
  assert.equal(res.items[0].reason, "XTC");
  assert.equal(res.items[1].kept, true);
  assert.equal(res.items[1].xtcCut, false);
});

test("rawCoverage sums raw token probabilities before renormalization", () => {
  const tokensWithLogprob = [
    { token: "a", logprob: Math.log(0.5) },
    { token: "b", logprob: Math.log(0.2) },
  ];
  const resLp = evaluateDistribution(tokensWithLogprob, 2.0, 0, 1.0, 0.0, 0.0, 0.1);
  assert.ok(Math.abs(resLp.rawCoverage - 0.7) < 1e-9);

  const tokensWithProb = [
    { token: "a", prob: 0.4, logprob: Math.log(0.4) },
    { token: "b", prob: 0.35, logprob: Math.log(0.35) },
  ];
  const resP = evaluateDistribution(tokensWithProb, 0.5, 0, 1.0, 0.0, 0.0, 0.1);
  assert.ok(Math.abs(resP.rawCoverage - 0.75) < 1e-9);

  const empty = evaluateDistribution([], 1.0, 0, 1.0, 0.0, 0.0, 0.1);
  assert.equal(empty.rawCoverage, 0);
});
