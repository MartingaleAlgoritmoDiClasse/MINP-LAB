// Frontend controller for MinP-Lab.

const el = (id) => document.getElementById(id);
const demo = typeof DemoController !== "undefined" ? DemoController : null;

let rawTokens = [];
let detectedProviders = {};
let rollouts = [];
let stopRequested = false;
let activeJobId = null;
let appConfig = null;

function formatToken(tok) {
  return JSON.stringify(tok).slice(1, -1);
}

function tokenToPromptText(token) {
  return (token || "")
    .replace(/<0x0A>/g, "\n")
    .replace(/<0x09>/g, "\t")
    .replace(/Ċ/g, "\n")
    .replace(/^[Ġ▁]+/, " ");
}

function clearNode(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function setPlaceholder(container, text) {
  clearNode(container);
  const placeholder = document.createElement("div");
  placeholder.className = "placeholder";
  placeholder.textContent = text;
  container.appendChild(placeholder);
}

function appendTextSpan(parent, className, text) {
  const span = document.createElement("span");
  span.className = className;
  span.textContent = text;
  parent.appendChild(span);
  return span;
}

function buildTooltip(tt, step, info, isDemoRollout) {
  clearNode(tt);

  const title = document.createElement("div");
  title.className = "tt-title";
  title.textContent = info.rank ? `${ordinal(info.rank)} most likely` : `>${info.alts.length}th most likely`;
  if (info.cutByA) {
    title.appendChild(document.createTextNode(" · "));
    const reasonTag = info.reason && info.reason !== "KEPT" ? ` (${info.reason})` : "";
    appendTextSpan(title, "tt-cut", `cut by A${reasonTag}`);
  }
  tt.appendChild(title);

  info.alts.slice(0, 5).forEach((alt, index) => {
    const row = document.createElement("div");
    row.className = `tt-row${alt.token === step.token ? " tt-chosen" : ""}`;
    appendTextSpan(row, "tt-rank", String(index + 1));
    appendTextSpan(row, "tt-tok", formatToken(alt.token));
    appendTextSpan(row, "tt-prob", `${((alt.sProb ?? alt.prob) * 100).toFixed(2)}%`);
    tt.appendChild(row);
  });

  if (info.rank && info.rank > 5) {
    const divider = document.createElement("div");
    divider.className = "tt-divider";
    tt.appendChild(divider);

    const chosenRow = document.createElement("div");
    chosenRow.className = "tt-row tt-chosen";
    appendTextSpan(chosenRow, "tt-rank", String(info.rank));
    appendTextSpan(chosenRow, "tt-tok", formatToken(step.token));
    appendTextSpan(chosenRow, "tt-prob", `${(info.chosenProb * 100).toFixed(2)}%`);
    tt.appendChild(chosenRow);
  }

  const foot = document.createElement("div");
  foot.className = "tt-foot";
  foot.textContent = `min-p A threshold: ${(info.thresholdA * 100).toFixed(2)}%`;
  tt.appendChild(foot);

  if (isDemoRollout) {
    const hint = document.createElement("div");
    hint.className = "tt-hint";
    hint.textContent = "Click to inspect this step in Panels A & B";
    tt.appendChild(hint);
  }
}

async function requestStop(jobId) {
  const res = await fetch("api/stop", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ job_id: jobId }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Failed to stop job");
  return data;
}

function getConn() {
  return {
    provider: el("provider").value,
    base_url: el("baseUrl").value.trim(),
    api_key: el("apiKey").value.trim(),
    model: el("modelSelect").value,
  };
}

function getPromptParts() {
  // Keep system and user text separate; providers decide whether to use native
  // chat endpoints or a raw completion fallback.
  return {
    system_prompt: el("systemPromptInput")?.value.trim() || "",
    prompt: el("promptInput").value,
  };
}

function providerCapabilities(providerName) {
  return appConfig?.providers?.[providerName] || {};
}

const SLIDER_DEFS = [
  { id: "temp", key: "temp", presetKey: "temp", type: "float", decimals: 2 },
  { id: "topK", key: "topK", presetKey: "top_k", type: "int" },
  { id: "topP", key: "topP", presetKey: "top_p", type: "float", decimals: 2 },
  { id: "minPA", key: "minPA", presetKey: "min_p_a", type: "float", decimals: 3 },
  { id: "minPB", key: "minPB", presetKey: "min_p_b", type: "float", decimals: 3 },
  { id: "repeatPenalty", type: "float", decimals: 2 },
  { id: "repeatLastN", type: "int" },
  { id: "xtcProb", key: "xtcProb", presetKey: "xtc_prob", type: "float", decimals: 2 },
  { id: "xtcThresh", key: "xtcThresh", presetKey: "xtc_thresh", type: "float", decimals: 2 },
];

const PROVIDER_PILLS = {
  pillLlama: "llama_cpp",
  pillOllama: "ollama",
  pillOpenAI: "openai_compat",
};

function getCurrentSliderParams() {
  const params = {};
  for (const s of SLIDER_DEFS) {
    if (!s.key) continue;
    params[s.key] = s.type === "int" ? parseInt(el(s.id).value, 10) : parseFloat(el(s.id).value);
  }
  return params;
}

function applySuggestedSampling(suggested) {
  if (!suggested) return;
  for (const s of SLIDER_DEFS) {
    if (s.presetKey && suggested[s.presetKey] !== undefined) {
      el(s.id).value = String(suggested[s.presetKey]);
    }
  }
}

const DEFAULT_PROVIDER_URLS = {
  llama_cpp: "http://127.0.0.1:8089",
  ollama: "http://127.0.0.1:11434",
  openai_compat: "http://127.0.0.1:8089/v1",
};

async function loadConfig() {
  if (typeof window !== "undefined" && window.location?.hostname?.endsWith(".github.io")) {
    appConfig = null;
    demo?.setUiMode(true);
    return false;
  }
  try {
    const res = await fetch("api/config");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (!data || typeof data !== "object" || !data.providers) {
      throw new Error("Invalid config response");
    }
    appConfig = data;

    const maxTokensInput = el("maxTokens");
    if (maxTokensInput && data.limits?.max_max_tokens) {
      maxTokensInput.max = String(data.limits.max_max_tokens);
      if ((parseInt(maxTokensInput.value, 10) || 0) > data.limits.max_max_tokens) {
        maxTokensInput.value = String(data.limits.max_max_tokens);
      }
    }

    const providerName = el("provider")?.value;
    if (providerName) applyProviderHint(providerName);
    demo?.setUiMode(false);
    return true;
  } catch {
    appConfig = null;
    demo?.setUiMode(true);
    return false;
  }
}

function getSampling(minPValue) {
  const seedRaw = el("seed").value.trim();
  return {
    temperature: parseFloat(el("temp").value),
    top_k: parseInt(el("topK").value, 10),
    top_p: parseFloat(el("topP").value),
    min_p: minPValue,
    repeat_penalty: parseFloat(el("repeatPenalty").value),
    repeat_last_n: parseInt(el("repeatLastN").value, 10),
    xtc_probability: parseFloat(el("xtcProb").value),
    xtc_threshold: parseFloat(el("xtcThresh").value),
    seed: seedRaw === "" ? null : parseInt(seedRaw, 10),
  };
}

function evaluateDistribution(tokens, temp, topK, topP, minP, xtcProb, xtcThresh) {
  if (!tokens.length) return { items: [], pMax: 0, cutoff: 0, entropy: 0, logPerplexity: 0 };

  let scaled;
  if (temp <= 0) {
    scaled = tokens.map((t, i) => ({ ...t, sProb: i === 0 ? 1 : 0 }));
  } else {
    const logits = tokens.map((t) => (t.logprob ?? Math.log(Math.max(t.prob, 1e-12))) / temp);
    const maxLogit = Math.max(...logits);
    const exps = logits.map((l) => Math.exp(l - maxLogit));
    const sumExp = exps.reduce((a, b) => a + b, 0);
    scaled = tokens.map((t, i) => ({ ...t, sProb: exps[i] / sumExp }));
  }

  scaled.sort((a, b) => b.sProb - a.sProb);
  const pMax = scaled[0]?.sProb || 0;
  const minPCutoff = minP * pMax;

  let entropy = 0;
  for (const t of scaled) {
    if (t.sProb > 0) entropy -= t.sProb * Math.log2(t.sProb);
  }
  const logPerplexity = entropy * Math.LN2;

  let cum = 0;
  const items = scaled.map((t, idx) => {
    const passTopK = topK <= 0 || idx < topK;
    const passTopP = cum < topP || idx === 0;
    cum += t.sProb;
    const passMinP = t.sProb >= minPCutoff;
    const kept = passTopK && passTopP && passMinP;
    const reason = kept ? "KEPT" : (!passMinP ? "MIN-P" : (!passTopK ? "TOP-K" : "TOP-P"));
    return { ...t, kept, reason, xtcCut: false };
  });

  if (xtcProb > 0) {
    const above = items.filter((it) => it.kept && it.sProb >= xtcThresh);
    if (above.length >= 2) {
      for (let i = 0; i < above.length - 1; i++) {
        above[i].kept = false;
        above[i].xtcCut = true;
        above[i].reason = "XTC";
      }
    }
  }

  return { items, pMax, cutoff: minPCutoff, entropy, logPerplexity };
}

function renderPanel(containerId, metaId, evalResult, otherKeptSet) {
  const container = el(containerId);
  clearNode(container);
  const keptCount = evalResult.items.filter((i) => i.kept).length;
  const metaEl = el(metaId);
  metaEl.textContent =
    `Kept: ${keptCount}/${evalResult.items.length}` +
    ` | threshold: ${(evalResult.cutoff * 100).toFixed(2)}%` +
    ` | H: ${evalResult.entropy.toFixed(2)} b` +
    ` | log PPL: ${evalResult.logPerplexity.toFixed(2)}`;
  metaEl.title = "Lower bound computed on the returned top-N tokens (up to 100 on llama-server, 20 on Ollama and OpenAI-compat).";

  const inspection = demo?.getActiveInspection() || null;
  const chosenToken = inspection?.source === "rollout" ? inspection.chosenToken : null;
  const maxBar = Math.max(evalResult.pMax, 0.01);

  for (const item of evalResult.items.slice(0, 60)) {
    const row = document.createElement("div");
    const onlyInThis = item.kept && otherKeptSet && !otherKeptSet.has(item.token);
    const isChosenStep = chosenToken !== null && item.token === chosenToken;
    const hasBranch = !!demo?.hasBranch(item.token);
    row.className = "token-row" +
      (onlyInThis ? " kept-only-b" : "") +
      (!item.kept && !item.xtcCut ? " pruned" : "") +
      (item.xtcCut ? " xtc-cut" : "") +
      (isChosenStep ? " chosen-step-token" : "") +
      (hasBranch ? " has-branch" : "");

    const label = document.createElement("span");
    label.className = "tok-label";
    label.title = hasBranch
      ? `${formatToken(item.token)} — click to continue this branch`
      : formatToken(item.token);
    label.textContent = formatToken(item.token);
    if (isChosenStep) {
      const pip = document.createElement("span");
      pip.className = "chosen-pip";
      pip.textContent = "picked";
      label.appendChild(pip);
    } else if (hasBranch) {
      const pip = document.createElement("span");
      pip.className = "branch-pip";
      pip.setAttribute?.("aria-hidden", "true");
      pip.textContent = "›";
      label.appendChild(pip);
    }

    const barWrap = document.createElement("div");
    barWrap.className = "bar-wrap";
    const barFill = document.createElement("div");
    barFill.className = "bar-fill";
    barFill.style.width = `${Math.max(1, (item.sProb / maxBar) * 100)}%`;
    barWrap.appendChild(barFill);

    row.appendChild(label);
    row.appendChild(barWrap);
    appendTextSpan(row, "tok-pct", `${(item.sProb * 100).toFixed(2)}%`);
    appendTextSpan(row, "tok-tag", onlyInThis ? "+INCLUDED" : item.reason);

    row.addEventListener("click", () => handlePanelTokenClick(item));
    container.appendChild(row);
  }
}

function handlePanelTokenClick(item) {
  if (demo?.handlePanelTokenClick(item)) return;

  const promptInput = el("promptInput");
  promptInput.value += tokenToPromptText(item.token);
  inspectNextToken();
}

function ordinal(n) {
  const s = ["th", "st", "nd", "rd"];
  const v = n % 100;
  return n + (s[(v - 20) % 100] || s[v] || s[0]);
}

function analyzeStep(step, minPA, sampling) {
  const rawAlts = (step.alternatives || []).slice();
  if (!rawAlts.length) {
    return { rank: null, chosenProb: null, cutByA: false, reason: "KEPT", alts: [], thresholdA: 0, entropy: 0 };
  }

  const evalRes = evaluateDistribution(
    rawAlts,
    sampling.temp,
    sampling.topK,
    sampling.topP,
    minPA,
    sampling.xtcProb,
    sampling.xtcThresh
  );
  const idx = evalRes.items.findIndex((a) => a.token === step.token);
  const matched = idx >= 0 ? evalRes.items[idx] : null;
  return {
    rank: idx >= 0 ? idx + 1 : null,
    chosenProb: matched ? matched.sProb : null,
    cutByA: matched ? !matched.kept : false,
    reason: matched ? matched.reason : "UNKNOWN",
    alts: evalRes.items,
    thresholdA: evalRes.cutoff,
    entropy: evalRes.entropy,
  };
}

function buildRolloutSparkline(rollout, stepPoints, isDemoMode) {
  const wrap = document.createElement("div");
  wrap.className = "rollout-sparkline-wrap";

  const label = document.createElement("span");
  label.className = "spark-label";
  const maxH = Math.max(0.5, ...stepPoints.map((p) => p.info.entropy || 0));
  label.textContent = `H max ${maxH.toFixed(1)}b`;
  wrap.appendChild(label);

  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("class", "rollout-sparkline-svg");
  svg.setAttribute("viewBox", "0 0 100 100");
  svg.setAttribute("preserveAspectRatio", "none");

  const n = stepPoints.length;
  const coords = stepPoints.map((p, idx) => {
    const x = n === 1 ? 50 : (idx / (n - 1)) * 100;
    const y = 92 - Math.min(1, (p.info.entropy || 0) / maxH) * 80;
    return { x, y };
  });

  const polyPoints = coords.map((c) => `${c.x.toFixed(2)},${c.y.toFixed(2)}`).join(" ");
  const areaPoints = `0,100 ${polyPoints} 100,100`;

  const area = document.createElementNS(svgNS, "polygon");
  area.setAttribute("class", "spark-area");
  area.setAttribute("points", areaPoints);
  svg.appendChild(area);

  const line = document.createElementNS(svgNS, "polyline");
  line.setAttribute("class", "spark-line");
  line.setAttribute("vector-effect", "non-scaling-stroke");
  line.setAttribute("points", polyPoints);
  svg.appendChild(line);

  wrap.appendChild(svg);

  const dotsLayer = document.createElement("div");
  dotsLayer.className = "spark-dots-layer";

  const hitsLayer = document.createElement("div");
  hitsLayer.className = "spark-hits-layer";

  stepPoints.forEach((p, idx) => {
    const c = coords[idx];
    if (p.info.cutByA || p.isActiveStep) {
      const dot = document.createElement("span");
      dot.className = "spark-dot" + (p.info.cutByA ? " cut-by-a" : "") + (p.isActiveStep ? " active-step" : "");
      dot.style.left = `${c.x}%`;
      dot.style.top = `${c.y}%`;
      dotsLayer.appendChild(dot);
    }

    const hit = document.createElement("div");
    hit.className = "spark-hit";
    hit.addEventListener("mouseenter", (e) => {
      if (!p.info.alts.length) return;
      const tt = el("tooltip");
      buildTooltip(tt, { token: p.token }, p.info, !!(rollout.isDemo || isDemoMode));
      tt.style.left = `${Math.min(window.innerWidth - 265, e.clientX + 12)}px`;
      tt.style.top = `${Math.min(window.innerHeight - 210, e.clientY + 12)}px`;
      tt.hidden = false;
    });
    hit.addEventListener("mouseleave", () => { el("tooltip").hidden = true; });
    hit.addEventListener("click", () => {
      el("tooltip").hidden = true;
      if (demo && (rollout.isDemo || isDemoMode)) {
        demo.inspectRolloutStep(rollout.id, p.stepIndex);
      } else {
        el("promptInput").value = p.currentFork;
        inspectNextToken();
      }
    });
    hitsLayer.appendChild(hit);
  });

  wrap.appendChild(dotsLayer);
  wrap.appendChild(hitsLayer);
  return wrap;
}

function renderRollouts() {
  const container = el("rolloutsContainer");
  if (!rollouts.length) {
    setPlaceholder(container, 'Click "Generate N rollouts" to create multiple stacked continuations (#1, #2, #3...) from the same prompt.');
    return;
  }

  const sampling = getCurrentSliderParams();
  const minPA = sampling.minPA;
  const inspection = demo?.getActiveInspection() || null;
  const isDemoMode = !!demo?.isActive();
  clearNode(container);

  rollouts.forEach((r) => {
    const card = document.createElement("div");
    card.className = "rollout-card";

    let cutCount = 0;
    let logprobSum = 0;
    let logprobCount = 0;
    const stepPoints = [];
    const textWrap = document.createElement("div");
    textWrap.className = "rollout-text";
    appendTextSpan(textWrap, "rollout-prompt-prefix", r.basePrompt);

    let forkPrefix = r.basePrompt;
    (r.history || []).forEach((step, stepIndex) => {
      const info = analyzeStep(step, minPA, sampling);
      if (info.cutByA) cutCount++;
      if (info.chosenProb !== null) {
        logprobSum += Math.log(Math.max(info.chosenProb, 1e-12));
        logprobCount++;
      }

      const isActiveStep =
        inspection?.source === "rollout" &&
        inspection.rolloutId === r.id &&
        inspection.stepIndex === stepIndex;

      const cls = "gen-tok" + (info.cutByA ? " cut-by-a" : "") + (isActiveStep ? " active-step" : "");
      const span = appendTextSpan(textWrap, cls, step.token);
      const currentFork = forkPrefix;
      forkPrefix += step.token;

      stepPoints.push({
        stepIndex,
        token: step.token,
        info,
        isActiveStep,
        currentFork,
      });

      span.addEventListener("mouseenter", (e) => {
        if (!info.alts.length) return;
        const tt = el("tooltip");
        buildTooltip(tt, step, info, !!(r.isDemo || isDemoMode));
        tt.style.left = `${Math.min(window.innerWidth - 265, e.clientX + 12)}px`;
        tt.style.top = `${Math.min(window.innerHeight - 210, e.clientY + 12)}px`;
        tt.hidden = false;
      });
      span.addEventListener("mouseleave", () => { el("tooltip").hidden = true; });
      span.addEventListener("click", () => {
        el("tooltip").hidden = true;
        if (demo && (r.isDemo || isDemoMode)) {
          demo.inspectRolloutStep(r.id, stepIndex);
        } else {
          el("promptInput").value = currentFork;
          inspectNextToken();
        }
      });
    });

    const head = document.createElement("div");
    head.className = "rollout-head";
    appendTextSpan(head, "rollout-num", `#${r.id}`);
    const tokenCount = (r.history || []).length;
    appendTextSpan(head, "", `• ${tokenCount} ${tokenCount === 1 ? "token" : "tokens"}`);
    if (logprobCount > 0) {
      const avgLp = logprobSum / logprobCount;
      appendTextSpan(head, "", `• avg logp: ${avgLp.toFixed(2)}`);
    }
    const statusText = r.done
      ? (r.error ? `• Error: ${r.error}` : (r.stopped ? "• Stopped" : "• Completed"))
      : (r.stopRequested ? "• Stopping..." : "• Generating...");
    appendTextSpan(head, "", statusText);
    if (cutCount > 0 && tokenCount > 0) {
      const cutPct = (cutCount / tokenCount) * 100;
      appendTextSpan(head, "rollout-cut-badge", `${cutCount} cut by A (${cutPct.toFixed(1)}%)`);
    }
    card.appendChild(head);

    if (stepPoints.length >= 2 && stepPoints.some((p) => p.info.alts.length > 0)) {
      card.appendChild(buildRolloutSparkline(r, stepPoints, isDemoMode));
    }

    if (r.reasoning) {
      const det = document.createElement("details");
      det.className = "reasoning-box";
      const summary = document.createElement("summary");
      summary.textContent = "Reasoning (reasoning_content)";
      const pre = document.createElement("pre");
      pre.textContent = r.reasoning;
      det.appendChild(summary);
      det.appendChild(pre);
      card.appendChild(det);
    }

    card.appendChild(textWrap);
    container.appendChild(card);
  });
}

function recomputeViews() {
  const { temp, topK, topP, minPA, minPB, xtcProb, xtcThresh } = getCurrentSliderParams();

  for (const s of SLIDER_DEFS) {
    const raw = el(s.id).value;
    el(`${s.id}Val`).textContent = s.type === "int" ? raw : parseFloat(raw).toFixed(s.decimals);
  }
  el("panelATitle").textContent = minPA.toFixed(3);
  el("panelBTitle").textContent = minPB.toFixed(3);

  if (rawTokens.length) {
    const resA = evaluateDistribution(rawTokens, temp, topK, topP, minPA, xtcProb, xtcThresh);
    const resB = evaluateDistribution(rawTokens, temp, topK, topP, minPB, xtcProb, xtcThresh);
    const keptA = new Set(resA.items.filter((i) => i.kept).map((i) => i.token));
    renderPanel("panelABars", "panelAMeta", resA, null);
    renderPanel("panelBBars", "panelBMeta", resB, keptA);
  }
  if (rollouts.length) renderRollouts();
}

function populateModels(models) {
  const sel = el("modelSelect");
  clearNode(sel);
  const items = models && models.length ? models : [{ id: "", label: "-- no models --" }];
  for (const m of items) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = m.label || m.id;
    sel.appendChild(opt);
  }
}

function applyProviderHint(providerName) {
  const caps = providerCapabilities(providerName);
  const chatLabel = caps.supports_native_chat
    ? "native chat generation enabled"
    : "raw completion generation only";
  const xtcLabel = caps.supports_native_xtc
    ? "XTC is sent natively"
    : "XTC is simulated in the UI only (not sent during generation)";
  el("xtcHint").textContent = `${providerName}: ${chatLabel}; ${xtcLabel}`;
}

function selectProvider(providerName, url, models) {
  el("provider").value = providerName;
  el("baseUrl").value = url;
  applyProviderHint(providerName);
  populateModels(models);
}

function updatePill(id, label, info) {
  const pill = el(id);
  if (!pill) return;
  const online = info && info.online;
  pill.className = `status-pill ${online ? "online" : "offline"}`;
  pill.textContent = online ? `${label}: ONLINE (${info.models.length} mod.)` : `${label}: offline`;
}

async function detectBackends() {
  try {
    const res = await fetch("api/detect");
    const data = await res.json();
    detectedProviders = data.providers || {};

    const llama = detectedProviders.llama_cpp;
    const ollama = detectedProviders.ollama;
    const openai = detectedProviders.openai_compat;
    updatePill("pillLlama", "llama-server", llama);
    updatePill("pillOllama", "Ollama", ollama);
    updatePill("pillOpenAI", "OpenAI-compat", openai);

    if (llama && llama.online) {
      selectProvider("llama_cpp", llama.url, llama.models);
      el("statusMsg").textContent = `Detected llama-server (${llama.models.length} models).`;
    } else if (ollama && ollama.online) {
      selectProvider("ollama", ollama.url, ollama.models);
      el("statusMsg").textContent = `Detected Ollama (${ollama.models.length} models).`;
    } else if (openai && openai.online) {
      selectProvider("openai_compat", openai.url, openai.models);
      el("statusMsg").textContent = `Detected OpenAI-compat (${openai.models.length} models).`;
    } else {
      el("statusMsg").textContent = "No local backend detected on the default ports (8089 / 11434).";
    }
  } catch {
    el("statusMsg").textContent = "Automatic detection is unavailable.";
  }
}

async function loadModels() {
  if (demo?.isActive()) {
    el("statusMsg").textContent = "Demo mode: run python3 app.py locally to connect to a model server.";
    const sel = el("modelSelect");
    if (sel) {
      clearNode(sel);
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "-- run python3 app.py locally --";
      sel.appendChild(opt);
    }
    return;
  }
  const conn = getConn();
  el("statusMsg").textContent = "Loading models...";
  try {
    const headers = conn.api_key ? { Authorization: `Bearer ${conn.api_key}` } : {};
    const url = `api/models?provider=${encodeURIComponent(conn.provider)}&base_url=${encodeURIComponent(conn.base_url)}`;
    const res = await fetch(url, { headers });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Failed to load models");
    populateModels(data.models || []);
    el("statusMsg").textContent = `${data.models.length} models found.`;
  } catch (err) {
    el("statusMsg").textContent = `Error: ${err.message}`;
  }
}

async function inspectNextToken() {
  const conn = getConn();
  const promptParts = getPromptParts();
  el("statusMsg").textContent = "Inspecting next token...";
  try {
    const res = await fetch("api/next_token", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...conn, ...promptParts, top_n: 100 }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Inspection failed");
    rawTokens = data.tokens || [];
    demo?.clearInspection();
    recomputeViews();
    el("statusMsg").textContent = `Received ${rawTokens.length} candidate tokens.`;
  } catch (err) {
    el("statusMsg").textContent = `Error: ${err.message}`;
  }
}

async function runSingleRollout(rolloutObj, conn, maxTokens, sampling) {
  const res = await fetch("api/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ...conn,
      prompt: rolloutObj.basePrompt,
      system_prompt: rolloutObj.systemPrompt,
      max_tokens: maxTokens,
      top_n: 20,
      sampling,
    }),
  });
  const { job_id, error } = await res.json();
  if (!res.ok) throw new Error(error || "Failed to start job");

  activeJobId = job_id;
  if (stopRequested) {
    rolloutObj.stopRequested = true;
    requestStop(job_id).catch(() => {});
  }

  return new Promise((resolve) => {
    const timer = setInterval(async () => {
      try {
        const sRes = await fetch(`api/status?job_id=${encodeURIComponent(job_id)}`);
        const job = await sRes.json();
        rolloutObj.reasoning = job.reasoning || "";
        rolloutObj.history = job.history || [];
        rolloutObj.done = !!job.done;
        rolloutObj.error = job.error || null;
        rolloutObj.stopRequested = !!job.stop_requested;
        rolloutObj.stopped = !!job.stopped;
        renderRollouts();
        if (job.done) {
          clearInterval(timer);
          if (activeJobId === job_id) activeJobId = null;
          resolve();
        }
      } catch (err) {
        clearInterval(timer);
        if (activeJobId === job_id) activeJobId = null;
        rolloutObj.done = true;
        rolloutObj.error = err.message;
        renderRollouts();
        resolve();
      }
    }, 200);
  });
}

async function generateRollouts() {
  stopRequested = false;
  const conn = getConn();
  const promptParts = getPromptParts();
  const maxTokens = parseInt(el("maxTokens").value, 10) || 64;
  const num = Math.max(1, Math.min(10, parseInt(el("numRollouts").value, 10) || 3));
  const minPB = parseFloat(el("minPB").value);

  el("generateBtn").disabled = true;
  if (el("stopGenBtn")) el("stopGenBtn").hidden = false;

  for (let i = 0; i < num; i++) {
    if (stopRequested) break;
    const sampling = getSampling(minPB);
    if (sampling.seed !== null) sampling.seed += i;

    const r = {
      id: rollouts.length + 1,
      basePrompt: promptParts.prompt,
      systemPrompt: promptParts.system_prompt,
      reasoning: "",
      history: [],
      done: false,
      stopRequested: false,
      stopped: false,
      error: null,
    };
    rollouts.push(r);
    el("statusMsg").textContent = `Generating rollout #${r.id} (${i + 1}/${num})...`;
    renderRollouts();
    try {
      await runSingleRollout(r, conn, maxTokens, sampling);
    } catch (err) {
      r.done = true;
      r.error = err.message;
      renderRollouts();
    }
  }

  activeJobId = null;
  el("generateBtn").disabled = false;
  if (el("stopGenBtn")) el("stopGenBtn").hidden = true;
  el("statusMsg").textContent = stopRequested ? "Generation stopped." : `Completed ${num} rollouts.`;
}

demo?.init({
  el,
  clearNode,
  formatToken,
  getRawTokens: () => rawTokens,
  setRawTokens: (tokens) => { rawTokens = tokens; },
  getRollouts: () => rollouts,
  setRollouts: (nextRollouts) => { rollouts = nextRollouts; },
  recomputeViews,
  getCurrentSliderParams,
  evaluateDistribution,
  applySuggestedSampling,
});

el("provider").addEventListener("change", (e) => {
  const providerName = e.target.value;
  const defaultUrl = appConfig?.providers?.[providerName]?.default_url || DEFAULT_PROVIDER_URLS[providerName];
  if (defaultUrl) el("baseUrl").value = defaultUrl;
  applyProviderHint(providerName);
});

Object.entries(PROVIDER_PILLS).forEach(([pillId, providerKey]) => {
  el(pillId)?.addEventListener("click", () => {
    const info = detectedProviders[providerKey];
    if (info) selectProvider(providerKey, info.url, info.models);
  });
});

SLIDER_DEFS.forEach(({ id }) => {
  el(id).addEventListener("input", recomputeViews);
});

el("loadModelsBtn").addEventListener("click", loadModels);
el("inspectBtn").addEventListener("click", inspectNextToken);
el("generateBtn").addEventListener("click", generateRollouts);

if (el("stopGenBtn")) {
  el("stopGenBtn").addEventListener("click", async () => {
    stopRequested = true;
    const current = rollouts[rollouts.length - 1];
    if (current && !current.done) {
      current.stopRequested = true;
      renderRollouts();
    }
    if (activeJobId) {
      try {
        await requestStop(activeJobId);
      } catch (err) {
        el("statusMsg").textContent = `Error stopping job: ${err.message}`;
      }
    }
  });
}

if (el("clearRolloutsBtn")) {
  el("clearRolloutsBtn").addEventListener("click", () => {
    rollouts = [];
    demo?.clearInspectionIfRollout();
    renderRollouts();
    el("statusMsg").textContent = "Rollouts cleared.";
  });
}

recomputeViews();
loadConfig().then((hasBackend) => {
  if (hasBackend) {
    detectBackends();
  } else {
    demo?.loadDemoData();
  }
});
