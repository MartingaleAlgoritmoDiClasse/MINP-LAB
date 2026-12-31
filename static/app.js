// Frontend controller for MinP-Lab.

const el = (id) => document.getElementById(id);

let rawTokens = [];
let detectedProviders = {};
let rollouts = [];
let stopRequested = false;
let activeJobId = null;
let appConfig = null;
let isDemoMode = false;
let demoPresets = [];
let currentPresetId = null;
let activeInspection = null; // { source: "prompt" | "rollout", rolloutId?, stepIndex?, chosenToken?, prefix? }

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

function getCurrentSliderParams() {
  return {
    temp: parseFloat(el("temp").value),
    topK: parseInt(el("topK").value, 10),
    topP: parseFloat(el("topP").value),
    minPA: parseFloat(el("minPA").value),
    minPB: parseFloat(el("minPB").value),
    xtcProb: parseFloat(el("xtcProb").value),
    xtcThresh: parseFloat(el("xtcThresh").value),
  };
}

function setDemoUiMode(enabled) {
  isDemoMode = enabled;
  document.body?.classList?.toggle("demo-mode", enabled);

  if (el("demoBadge")) el("demoBadge").hidden = !enabled;
  if (el("demoHeaderActions")) el("demoHeaderActions").hidden = !enabled;
  if (el("demoPromptPreview")) el("demoPromptPreview").hidden = !enabled;

  const rolloutsMeta = el("rolloutsMeta");
  if (rolloutsMeta) {
    clearNode(rolloutsMeta);
    rolloutsMeta.appendChild(document.createTextNode("Green tokens are "));
    const strong = document.createElement("strong");
    strong.textContent = "cut by A";
    rolloutsMeta.appendChild(strong);
    rolloutsMeta.appendChild(
      document.createTextNode(
        enabled
          ? " • Hover for alternatives • Click any token to inspect its step"
          : " • Hover to inspect alternatives • Click to fork"
      )
    );
  }
}

async function loadConfig() {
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
    setDemoUiMode(false);
    return true;
  } catch {
    appConfig = null;
    setDemoUiMode(true);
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
  if (!tokens.length) return { items: [], pMax: 0, cutoff: 0, entropy: 0, perplexity: 1 };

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
  const perplexity = Math.pow(2, entropy);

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

  return { items, pMax, cutoff: minPCutoff, entropy, perplexity };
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
    ` | PPL: ${evalResult.perplexity.toFixed(1)}`;
  metaEl.title = "Lower bound computed on the returned top-N tokens (up to 100 on llama-server, 20 on Ollama and OpenAI-compat).";

  const chosenToken = activeInspection?.source === "rollout" ? activeInspection.chosenToken : null;
  const currentBranches = getCurrentBranches();
  const maxBar = Math.max(evalResult.pMax, 0.01);
  for (const item of evalResult.items.slice(0, 60)) {
    const row = document.createElement("div");
    const onlyInThis = item.kept && otherKeptSet && !otherKeptSet.has(item.token);
    const isChosenStep = chosenToken !== null && item.token === chosenToken;
    const hasBranch = !!(currentBranches && Object.prototype.hasOwnProperty.call(currentBranches, item.token));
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

function getCurrentPreset() {
  return demoPresets.find((p) => p.id === currentPresetId) || null;
}

function getCurrentBranches() {
  if (activeInspection?.source === "branch" && branchPath.length > 0) {
    return branchPath[branchPath.length - 1].node?.branches || null;
  }
  if (!activeInspection || activeInspection.source === "prompt") {
    return getCurrentPreset()?.branches || null;
  }
  return null;
}

function isTokenCutByA(token) {
  if (!rawTokens.length) return false;
  const s = getCurrentSliderParams();
  const resA = evaluateDistribution(rawTokens, s.temp, s.topK, s.topP, s.minPA, s.xtcProb, s.xtcThresh);
  const found = resA.items.find((it) => it.token === token);
  return !!(found && !found.kept);
}

function stepIntoBranch(token) {
  const branches = getCurrentBranches();
  if (!branches || !Object.prototype.hasOwnProperty.call(branches, token)) return false;

  const nextNode = branches[token];
  if (!nextNode || !Array.isArray(nextNode.tokens)) return false;

  const preset = getCurrentPreset();
  const cutByA = isTokenCutByA(token);
  branchPath.push({ token, cutByA, node: nextNode });
  rawTokens = nextNode.tokens.map((t) => ({ ...t }));
  activeInspection = { source: "branch" };

  if (preset) {
    updateDemoPromptPreview(preset.prompt, preset.system_prompt, branchPath);
  }
  updateInspectContextBar();
  recomputeViews();

  const childCount = Object.keys(nextNode.branches || {}).length;
  el("statusMsg").textContent = childCount > 0
    ? `Turn ${branchPath.length}: picked "${formatToken(token)}" (${childCount} branch${childCount === 1 ? "" : "es"} marked ›).`
    : `Turn ${branchPath.length}: picked "${formatToken(token)}" (end of recorded branch — Undo or Reset to explore more).`;
  return true;
}

function undoBranchStep() {
  if (branchPath.length <= 1) {
    resetToPresetPrompt();
    return;
  }
  branchPath.pop();
  const tip = branchPath[branchPath.length - 1];
  const preset = getCurrentPreset();
  rawTokens = (tip.node?.tokens || []).map((t) => ({ ...t }));
  activeInspection = { source: "branch" };
  if (preset) {
    updateDemoPromptPreview(preset.prompt, preset.system_prompt, branchPath);
  }
  updateInspectContextBar();
  recomputeViews();
  el("statusMsg").textContent = `Returned to turn ${branchPath.length} ("${formatToken(tip.token)}").`;
}

function handlePanelTokenClick(item) {
  if (isDemoMode || activeInspection) {
    // 1. Follow a recorded interactive branch if available at this turn.
    if (stepIntoBranch(item.token)) {
      return;
    }

    // 2. Otherwise follow a recorded rollout step when clicking a token that matches it.
    if (activeInspection?.source === "rollout") {
      const r = rollouts.find((ro) => ro.id === activeInspection.rolloutId);
      const nextIdx = activeInspection.stepIndex + 1;
      if (r && r.history?.[nextIdx]?.token === item.token) {
        inspectRolloutStep(r.id, nextIdx);
        return;
      }
    } else if (!activeInspection || activeInspection.source === "prompt") {
      const match = rollouts.find((ro) => ro.isDemo && ro.history?.[0]?.token === item.token);
      if (match) {
        inspectRolloutStep(match.id, 0);
        return;
      }
    }

    if (isDemoMode) {
      el("statusMsg").textContent =
        `Demo mode: "${formatToken(item.token)}" has no recorded branch here. Click a token marked › or run locally to fork live.`;
      return;
    }
  }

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
  if (!rawAlts.length) return { rank: null, chosenProb: null, cutByA: false, reason: "KEPT", alts: [], thresholdA: 0 };

  if (sampling) {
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
    };
  }

  const alts = rawAlts.sort((a, b) => b.prob - a.prob);
  const thresholdA = minPA * (alts[0].prob || 0);
  const idx = alts.findIndex((a) => a.token === step.token);
  const chosenProb = idx >= 0 ? alts[idx].prob : null;
  const cutByA = chosenProb !== null && chosenProb < thresholdA;
  return {
    rank: idx >= 0 ? idx + 1 : null,
    chosenProb,
    cutByA,
    reason: cutByA ? "MIN-P" : "KEPT",
    alts,
    thresholdA,
  };
}

function renderRollouts() {
  const container = el("rolloutsContainer");
  if (!rollouts.length) {
    setPlaceholder(container, 'Click "Generate N rollouts" to create multiple stacked continuations (#1, #2, #3...) from the same prompt.');
    return;
  }

  const sampling = getCurrentSliderParams();
  const minPA = sampling.minPA;
  clearNode(container);

  rollouts.forEach((r) => {
    const card = document.createElement("div");
    card.className = "rollout-card";

    let cutCount = 0;
    let logprobSum = 0;
    let logprobCount = 0;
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
        activeInspection?.source === "rollout" &&
        activeInspection.rolloutId === r.id &&
        activeInspection.stepIndex === stepIndex;

      const cls = "gen-tok" + (info.cutByA ? " cut-by-a" : "") + (isActiveStep ? " active-step" : "");
      const span = appendTextSpan(textWrap, cls, step.token);
      const currentFork = forkPrefix;
      forkPrefix += step.token;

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
        if (r.isDemo || isDemoMode) {
          inspectRolloutStep(r.id, stepIndex);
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

function updateInspectContextBar() {
  const bar = el("inspectContextBar");
  const label = el("inspectContextLabel");
  const sub = el("inspectContextSub");
  const nav = el("stepNavControls");
  const branchNav = el("branchNavControls");
  if (!bar || !label || !sub || !nav) return;

  if (!activeInspection || activeInspection.source === "prompt") {
    bar.hidden = true;
    bar.classList?.remove("branch-mode");
    return;
  }

  if (activeInspection.source === "branch" && branchPath.length > 0) {
    bar.hidden = false;
    bar.classList?.add("branch-mode");
    nav.hidden = true;
    if (branchNav) branchNav.hidden = false;

    const tip = branchPath[branchPath.length - 1];
    const childCount = Object.keys(tip.node?.branches || {}).length;
    const cutTag = tip.cutByA ? " · cut by A" : "";
    const endTag = childCount === 0 ? " · end of branch" : "";
    label.textContent = `Exploring branch · Turn ${branchPath.length} · picked "${formatToken(tip.token)}"${cutTag}${endTag}`;
    sub.textContent = childCount > 0
      ? `${childCount} next token${childCount === 1 ? "" : "s"} marked › — click to continue, ← Undo, or Esc to reset`
      : `Leaf reached — click ← Undo to try another token or Reset (Esc)`;
    if (el("branchUndoBtn")) el("branchUndoBtn").disabled = false;
    return;
  }

  if (activeInspection.source !== "rollout") {
    bar.hidden = true;
    bar.classList?.remove("branch-mode");
    return;
  }

  bar.hidden = false;
  bar.classList?.remove("branch-mode");
  if (branchNav) branchNav.hidden = true;
  const r = rollouts.find((ro) => ro.id === activeInspection.rolloutId);
  const total = r?.history?.length || 0;
  const idx = activeInspection.stepIndex;
  label.textContent = `Rollout #${activeInspection.rolloutId} · Step ${idx + 1}/${total} · picked "${formatToken(activeInspection.chosenToken)}"`;
  const prefix = activeInspection.prefix || "";
  const trimmed = prefix.length > 72 ? `…${prefix.slice(-72)}` : prefix;
  sub.textContent = `Context: "${trimmed}"`;
  nav.hidden = false;
  if (el("prevStepBtn")) el("prevStepBtn").disabled = idx <= 0;
  if (el("nextStepBtn")) el("nextStepBtn").disabled = idx >= total - 1;
}

function inspectRolloutStep(rolloutId, stepIndex) {
  const r = rollouts.find((ro) => ro.id === rolloutId);
  if (!r || !r.history || stepIndex < 0 || stepIndex >= r.history.length) return;

  const preset = getCurrentPreset();
  if (branchPath.length > 0) {
    branchPath = [];
    if (preset) updateDemoPromptPreview(preset.prompt, preset.system_prompt);
  }

  const step = r.history[stepIndex];
  const prefix = r.basePrompt + r.history.slice(0, stepIndex).map((s) => s.token).join("");
  activeInspection = {
    source: "rollout",
    rolloutId: r.id,
    stepIndex,
    chosenToken: step.token,
    prefix,
  };
  rawTokens = step.alternatives || [];
  updateInspectContextBar();
  recomputeViews();

  el("statusMsg").textContent =
    `Inspecting rollout #${r.id}, step ${stepIndex + 1}/${r.history.length} ("${formatToken(step.token)}").`;

  const bar = el("inspectContextBar");
  if (bar && typeof bar.getBoundingClientRect === "function") {
    const rect = bar.getBoundingClientRect();
    if (rect.top < 0 || rect.bottom > window.innerHeight) {
      bar.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
    }
  }
}

function resetToPresetPrompt() {
  const preset = getCurrentPreset();
  if (!preset) return;
  branchPath = [];
  el("promptInput").value = preset.prompt || "";
  if (el("systemPromptInput")) el("systemPromptInput").value = preset.system_prompt || "";
  updateDemoPromptPreview(preset.prompt, preset.system_prompt);
  rawTokens = (preset.tokens || []).map((t) => ({ ...t }));
  activeInspection = { source: "prompt" };
  updateInspectContextBar();
  recomputeViews();
  el("statusMsg").textContent = `Showing prompt distribution for "${preset.label}".`;
}

function recomputeViews() {
  const { temp, topK, topP, minPA, minPB, xtcProb, xtcThresh } = getCurrentSliderParams();

  el("tempVal").textContent = temp.toFixed(2);
  el("topKVal").textContent = topK;
  el("topPVal").textContent = topP.toFixed(2);
  el("minPAVal").textContent = minPA.toFixed(3);
  el("minPBVal").textContent = minPB.toFixed(3);
  el("panelATitle").textContent = minPA.toFixed(3);
  el("panelBTitle").textContent = minPB.toFixed(3);
  el("repeatPenaltyVal").textContent = parseFloat(el("repeatPenalty").value).toFixed(2);
  el("repeatLastNVal").textContent = el("repeatLastN").value;
  el("xtcProbVal").textContent = xtcProb.toFixed(2);
  el("xtcThreshVal").textContent = xtcThresh.toFixed(2);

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

function applySuggestedSampling(suggested) {
  if (!suggested) return;
  if (suggested.temp !== undefined) el("temp").value = String(suggested.temp);
  if (suggested.top_k !== undefined) el("topK").value = String(suggested.top_k);
  if (suggested.top_p !== undefined) el("topP").value = String(suggested.top_p);
  if (suggested.min_p_a !== undefined) el("minPA").value = String(suggested.min_p_a);
  if (suggested.min_p_b !== undefined) el("minPB").value = String(suggested.min_p_b);
  if (suggested.xtc_prob !== undefined) el("xtcProb").value = String(suggested.xtc_prob);
  if (suggested.xtc_thresh !== undefined) el("xtcThresh").value = String(suggested.xtc_thresh);
}

function updateDemoPromptPreview(promptText, systemPrompt, chosenTokens = []) {
  const preview = el("demoPromptPreview");
  const textEl = el("demoPromptText");
  const sysEl = el("demoSystemBadge");
  if (!preview || !textEl) return;

  clearNode(textEl);
  textEl.appendChild(document.createTextNode(promptText || ""));
  if (Array.isArray(chosenTokens) && chosenTokens.length > 0) {
    for (const step of chosenTokens) {
      const span = document.createElement("span");
      span.className = `prompt-chosen-tok${step.cutByA ? " cut-by-a" : ""}`;
      span.textContent = step.token;
      textEl.appendChild(span);
    }
  }
  if (sysEl) {
    const trimmed = (systemPrompt || "").trim();
    if (trimmed) {
      sysEl.textContent = `System: ${trimmed}`;
      sysEl.hidden = false;
    } else {
      sysEl.textContent = "";
      sysEl.hidden = true;
    }
  }
}

function renderPresetBar() {
  const bar = el("demoBar");
  const list = el("presetList");
  if (!bar || !list) return;

  if (!demoPresets.length) {
    bar.hidden = true;
    return;
  }

  bar.hidden = false;
  clearNode(list);
  demoPresets.forEach((preset) => {
    const btn = document.createElement("button");
    btn.type = "button";
    const isActive = preset.id === currentPresetId;
    btn.className = `preset-btn${isActive ? " active" : ""}`;
    btn.setAttribute?.("aria-pressed", isActive ? "true" : "false");
    btn.title = preset.description || "";
    btn.textContent = preset.label;
    btn.addEventListener("click", () => selectDemoPreset(preset.id, { applySliders: true }));
    list.appendChild(btn);
  });
}

function selectDemoPreset(presetId, { applySliders = true } = {}) {
  const preset = demoPresets.find((p) => p.id === presetId);
  if (!preset) return;

  currentPresetId = preset.id;
  branchPath = [];
  el("promptInput").value = preset.prompt || "";
  if (el("systemPromptInput")) el("systemPromptInput").value = preset.system_prompt || "";
  updateDemoPromptPreview(preset.prompt, preset.system_prompt);
  if (applySliders) applySuggestedSampling(preset.suggested_sampling);

  rawTokens = (preset.tokens || []).map((t) => ({ ...t }));
  rollouts = (preset.rollouts || []).map((r) => ({ ...r, isDemo: true }));
  activeInspection = { source: "prompt" };

  renderPresetBar();
  updateInspectContextBar();
  recomputeViews();
  const branchCount = Object.keys(preset.branches || {}).length;
  el("statusMsg").textContent = branchCount > 0
    ? `Scenario "${preset.label}" loaded — click any token marked › to explore (${branchCount} root branches).`
    : `Scenario "${preset.label}" loaded (${rawTokens.length} tokens, ${rollouts.length} rollouts).`;
}

async function loadDemoData() {
  el("statusMsg").textContent = "Loading demo data...";
  try {
    const res = await fetch("demo_data.json");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    if (Array.isArray(data.presets) && data.presets.length > 0) {
      demoPresets = data.presets;
      const targetId = currentPresetId && demoPresets.some((p) => p.id === currentPresetId)
        ? currentPresetId
        : demoPresets[0].id;
      selectDemoPreset(targetId, { applySliders: true });
      return;
    }

    // Fallback for legacy single-scenario demo_data.json
    demoPresets = [];
    currentPresetId = null;
    el("promptInput").value = data.prompt || "";
    if (el("systemPromptInput")) el("systemPromptInput").value = data.system_prompt || "";
    updateDemoPromptPreview(data.prompt, data.system_prompt);
    rawTokens = data.tokens || [];
    rollouts = (data.rollouts || []).map((r) => ({ ...r, isDemo: true }));
    activeInspection = { source: "prompt" };
    renderPresetBar();
    updateInspectContextBar();
    recomputeViews();
    el("statusMsg").textContent = `Demo loaded (${rawTokens.length} tokens, ${rollouts.length} rollouts).`;
  } catch (err) {
    el("statusMsg").textContent = `Demo error: ${err.message}`;
  }
}

async function loadModels() {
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
    activeInspection = null;
    updateInspectContextBar();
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

el("provider").addEventListener("change", (e) => {
  const providerName = e.target.value;
  const defaultUrl = appConfig?.providers?.[providerName]?.default_url;
  if (defaultUrl) {
    el("baseUrl").value = defaultUrl;
  }
  applyProviderHint(providerName);
});

el("pillLlama").addEventListener("click", () => {
  const info = detectedProviders.llama_cpp;
  if (info) selectProvider("llama_cpp", info.url, info.models);
});

el("pillOllama").addEventListener("click", () => {
  const info = detectedProviders.ollama;
  if (info) selectProvider("ollama", info.url, info.models);
});

el("pillOpenAI")?.addEventListener("click", () => {
  const info = detectedProviders.openai_compat;
  if (info) selectProvider("openai_compat", info.url, info.models);
});

["temp", "topK", "topP", "minPA", "minPB", "repeatPenalty", "repeatLastN", "xtcProb", "xtcThresh"].forEach((id) => {
  el(id).addEventListener("input", recomputeViews);
});

el("loadModelsBtn").addEventListener("click", loadModels);
el("inspectBtn").addEventListener("click", inspectNextToken);
el("generateBtn").addEventListener("click", generateRollouts);
el("loadDemoBtn")?.addEventListener("click", loadDemoData);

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
    if (activeInspection?.source === "rollout") {
      activeInspection = demoPresets.length ? { source: "prompt" } : null;
      updateInspectContextBar();
    }
    renderRollouts();
    el("statusMsg").textContent = "Rollouts cleared.";
  });
}

if (el("toggleConnBtn")) {
  el("toggleConnBtn").addEventListener("click", () => {
    const shown = document.body?.classList?.toggle("show-connection");
    el("toggleConnBtn").setAttribute?.("aria-expanded", shown ? "true" : "false");
    el("toggleConnBtn").textContent = shown ? "Hide connection" : "Connect";
  });
}

if (el("resetSlidersBtn")) {
  el("resetSlidersBtn").addEventListener("click", () => {
    const preset = demoPresets.find((p) => p.id === currentPresetId);
    if (preset?.suggested_sampling) {
      applySuggestedSampling(preset.suggested_sampling);
      recomputeViews();
      el("statusMsg").textContent = `Sliders reset for "${preset.label}".`;
    }
  });
}

if (el("prevStepBtn")) {
  el("prevStepBtn").addEventListener("click", () => {
    if (activeInspection?.source === "rollout" && activeInspection.stepIndex > 0) {
      inspectRolloutStep(activeInspection.rolloutId, activeInspection.stepIndex - 1);
    }
  });
}

if (el("nextStepBtn")) {
  el("nextStepBtn").addEventListener("click", () => {
    if (activeInspection?.source === "rollout") {
      inspectRolloutStep(activeInspection.rolloutId, activeInspection.stepIndex + 1);
    }
  });
}

if (el("backToPromptBtn")) {
  el("backToPromptBtn").addEventListener("click", resetToPresetPrompt);
}

if (el("branchUndoBtn")) {
  el("branchUndoBtn").addEventListener("click", undoBranchStep);
}

if (el("branchResetBtn")) {
  el("branchResetBtn").addEventListener("click", resetToPresetPrompt);
}

document.addEventListener?.("keydown", (e) => {
  const tag = e.target?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

  if (activeInspection?.source === "branch") {
    if (e.key === "ArrowLeft" || e.key === "Backspace") {
      e.preventDefault();
      undoBranchStep();
    } else if (e.key === "Escape") {
      resetToPresetPrompt();
    }
    return;
  }

  if (activeInspection?.source !== "rollout") return;

  if (e.key === "ArrowLeft" && activeInspection.stepIndex > 0) {
    e.preventDefault();
    inspectRolloutStep(activeInspection.rolloutId, activeInspection.stepIndex - 1);
  } else if (e.key === "ArrowRight") {
    const r = rollouts.find((ro) => ro.id === activeInspection.rolloutId);
    if (r && activeInspection.stepIndex < (r.history?.length || 0) - 1) {
      e.preventDefault();
      inspectRolloutStep(activeInspection.rolloutId, activeInspection.stepIndex + 1);
    }
  } else if (e.key === "Escape") {
    resetToPresetPrompt();
  }
});

recomputeViews();
loadConfig().then((hasBackend) => {
  if (hasBackend) {
    detectBackends();
  } else {
    loadDemoData();
  }
});
