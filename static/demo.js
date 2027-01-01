// Static demo mode, presets, rollout step inspection, and interactive branch trees for MinP-Lab.

const DemoController = (() => {
  let el;
  let clearNode;
  let formatToken;
  let getRawTokens;
  let setRawTokens;
  let getRollouts;
  let setRollouts;
  let recomputeViews;
  let getCurrentSliderParams;
  let evaluateDistribution;
  let applySuggestedSampling;

  let isDemoMode = false;
  let demoPresets = [];
  let currentPresetId = null;
  let branchPath = []; // [{ token, cutByA, node }]
  let activeInspection = null; // { source: "prompt" | "rollout" | "branch", rolloutId?, stepIndex?, chosenToken?, prefix? }

  function getCurrentPreset() {
    return demoPresets.find((p) => p.id === currentPresetId) || null;
  }

  function setUiMode(enabled) {
    isDemoMode = enabled;
    document.body?.classList?.toggle("demo-mode", enabled);

    if (el("demoBadge")) el("demoBadge").hidden = !enabled;
    if (el("demoHeaderActions")) el("demoHeaderActions").hidden = !enabled;
    if (el("demoPromptPreview")) el("demoPromptPreview").hidden = !enabled;

    const demoPillLabels = [
      ["pillLlama", "llama-server"],
      ["pillOllama", "Ollama"],
      ["pillOpenAI", "OpenAI-compat"],
    ];
    if (enabled) {
      demoPillLabels.forEach(([id, label]) => {
        const pill = el(id);
        if (!pill) return;
        pill.className = "status-pill offline";
        pill.textContent = `${label}: local only`;
        pill.title = "Static demo mode: run `python3 app.py` locally to auto-detect and connect to local models.";
      });
    }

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

  function updatePromptPreview(promptText, systemPrompt, chosenTokens = []) {
    const preview = el("demoPromptPreview");
    const textEl = el("demoPromptText");
    const sysEl = el("demoSystemBadge");
    if (!preview || !textEl) return;

    clearNode(textEl);
    textEl.appendChild(document.createTextNode(promptText || ""));
    for (const step of chosenTokens) {
      const span = document.createElement("span");
      span.className = `prompt-chosen-tok${step.cutByA ? " cut-by-a" : ""}`;
      span.textContent = step.token;
      textEl.appendChild(span);
    }
    if (sysEl) {
      const trimmed = (systemPrompt || "").trim();
      sysEl.textContent = trimmed ? `System: ${trimmed}` : "";
      sysEl.hidden = !trimmed;
    }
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

  function hasBranch(token) {
    const branches = getCurrentBranches();
    return !!(branches && Object.prototype.hasOwnProperty.call(branches, token));
  }

  function isTokenCutByA(token) {
    const rawTokens = getRawTokens();
    if (!rawTokens.length) return false;
    const s = getCurrentSliderParams();
    const resA = evaluateDistribution(rawTokens, s.temp, s.topK, s.topP, s.minPA, s.xtcProb, s.xtcThresh);
    const found = resA.items.find((it) => it.token === token);
    return !!(found && !found.kept);
  }

  function applyBranchTip(tip, message) {
    const preset = getCurrentPreset();
    setRawTokens((tip.node?.tokens || []).map((t) => ({ ...t })));
    activeInspection = { source: "branch" };
    if (preset) updatePromptPreview(preset.prompt, preset.system_prompt, branchPath);
    updateContextBar();
    recomputeViews();
    el("statusMsg").textContent = message;
  }

  function stepIntoBranch(token) {
    const branches = getCurrentBranches();
    if (!branches || !Object.prototype.hasOwnProperty.call(branches, token)) return false;

    const nextNode = branches[token];
    if (!nextNode || !Array.isArray(nextNode.tokens)) return false;

    const tip = { token, cutByA: isTokenCutByA(token), node: nextNode };
    branchPath.push(tip);
    const childCount = Object.keys(nextNode.branches || {}).length;
    const message = childCount > 0
      ? `Turn ${branchPath.length}: picked "${formatToken(token)}" (${childCount} branch${childCount === 1 ? "" : "es"} marked ›).`
      : `Turn ${branchPath.length}: picked "${formatToken(token)}" (end of recorded branch — Undo or Reset to explore more).`;
    applyBranchTip(tip, message);
    return true;
  }

  function undoBranchStep() {
    if (branchPath.length <= 1) {
      resetToPrompt();
      return;
    }
    branchPath.pop();
    const tip = branchPath[branchPath.length - 1];
    applyBranchTip(tip, `Returned to turn ${branchPath.length} ("${formatToken(tip.token)}").`);
  }

  function handlePanelTokenClick(item) {
    if (!isDemoMode && !activeInspection) return false;
    if (stepIntoBranch(item.token)) return true;

    const rollouts = getRollouts();
    if (activeInspection?.source === "rollout") {
      const r = rollouts.find((ro) => ro.id === activeInspection.rolloutId);
      const nextIdx = activeInspection.stepIndex + 1;
      if (r && r.history?.[nextIdx]?.token === item.token) {
        inspectRolloutStep(r.id, nextIdx);
        return true;
      }
    } else if (!activeInspection || activeInspection.source === "prompt") {
      const match = rollouts.find((ro) => ro.isDemo && ro.history?.[0]?.token === item.token);
      if (match) {
        inspectRolloutStep(match.id, 0);
        return true;
      }
    }

    if (isDemoMode) {
      el("statusMsg").textContent =
        `Demo mode: "${formatToken(item.token)}" has no recorded branch here. Click a token marked › or run locally to fork live.`;
      return true;
    }
    return false;
  }

  function updateContextBar() {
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
        : "Leaf reached — click ← Undo to try another token or Reset (Esc)";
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
    const r = getRollouts().find((ro) => ro.id === activeInspection.rolloutId);
    const total = r?.history?.length || 0;
    const idx = activeInspection.stepIndex;
    const prefix = activeInspection.prefix || "";
    const trimmed = prefix.length > 72 ? `…${prefix.slice(-72)}` : prefix;
    label.textContent = `Rollout #${activeInspection.rolloutId} · Step ${idx + 1}/${total} · picked "${formatToken(activeInspection.chosenToken)}"`;
    sub.textContent = `Context: "${trimmed}"`;
    nav.hidden = false;
    if (el("prevStepBtn")) el("prevStepBtn").disabled = idx <= 0;
    if (el("nextStepBtn")) el("nextStepBtn").disabled = idx >= total - 1;
  }

  function inspectRolloutStep(rolloutId, stepIndex) {
    const r = getRollouts().find((ro) => ro.id === rolloutId);
    if (!r || !r.history || stepIndex < 0 || stepIndex >= r.history.length) return;

    const preset = getCurrentPreset();
    if (branchPath.length > 0) {
      branchPath = [];
      if (preset) updatePromptPreview(preset.prompt, preset.system_prompt);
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
    setRawTokens(step.alternatives || []);
    updateContextBar();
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

  function resetToPrompt() {
    const preset = getCurrentPreset();
    if (!preset) return;
    branchPath = [];
    el("promptInput").value = preset.prompt || "";
    if (el("systemPromptInput")) el("systemPromptInput").value = preset.system_prompt || "";
    updatePromptPreview(preset.prompt, preset.system_prompt);
    setRawTokens((preset.tokens || []).map((t) => ({ ...t })));
    activeInspection = { source: "prompt" };
    updateContextBar();
    recomputeViews();
    el("statusMsg").textContent = `Showing prompt distribution for "${preset.label}".`;
  }

  function clearInspection() {
    branchPath = [];
    activeInspection = null;
    updateContextBar();
  }

  function clearInspectionIfRollout() {
    if (activeInspection?.source === "rollout") {
      activeInspection = demoPresets.length ? { source: "prompt" } : null;
      updateContextBar();
    }
  }

  function renderPresetBar() {
    const bar = el("demoBar");
    const list = el("presetList");
    if (!bar || !list) return;

    if (demoPresets.length <= 1) {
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
      btn.addEventListener("click", () => selectPreset(preset.id, { applySliders: true }));
      list.appendChild(btn);
    });
  }

  function selectPreset(presetId, { applySliders = true } = {}) {
    const preset = demoPresets.find((p) => p.id === presetId);
    if (!preset) return;

    currentPresetId = preset.id;
    branchPath = [];
    el("promptInput").value = preset.prompt || "";
    if (el("systemPromptInput")) el("systemPromptInput").value = preset.system_prompt || "";
    updatePromptPreview(preset.prompt, preset.system_prompt);
    if (applySliders) applySuggestedSampling(preset.suggested_sampling);

    const tokens = (preset.tokens || []).map((t) => ({ ...t }));
    const rollouts = (preset.rollouts || []).map((r) => ({ ...r, isDemo: true }));
    setRawTokens(tokens);
    setRollouts(rollouts);
    activeInspection = { source: "prompt" };

    renderPresetBar();
    updateContextBar();
    recomputeViews();
    const branchCount = Object.keys(preset.branches || {}).length;
    el("statusMsg").textContent = branchCount > 0
      ? `Scenario "${preset.label}" loaded — click any token marked › to explore (${branchCount} root branches).`
      : `Scenario "${preset.label}" loaded (${tokens.length} tokens, ${rollouts.length} rollouts).`;
  }

  async function loadDemoData() {
    el("statusMsg").textContent = "Loading demo data...";
    try {
      const res = await fetch("demo_data.json");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      // Normalize legacy single-scenario files into the presets list.
      demoPresets = Array.isArray(data.presets) && data.presets.length > 0
        ? data.presets
        : [{
            id: "default",
            label: "Demo",
            prompt: data.prompt || "",
            system_prompt: data.system_prompt || "",
            tokens: data.tokens || [],
            rollouts: data.rollouts || [],
          }];

      const targetId = currentPresetId && demoPresets.some((p) => p.id === currentPresetId)
        ? currentPresetId
        : demoPresets[0].id;
      selectPreset(targetId, { applySliders: true });
    } catch (err) {
      el("statusMsg").textContent = `Demo error: ${err.message}`;
    }
  }

  function handleKeydown(e) {
    const tag = e.target?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

    if (activeInspection?.source === "branch") {
      if (e.key === "ArrowLeft" || e.key === "Backspace") {
        e.preventDefault();
        undoBranchStep();
      } else if (e.key === "Escape") {
        resetToPrompt();
      }
      return;
    }

    if (activeInspection?.source !== "rollout") return;
    if (e.key === "ArrowLeft" && activeInspection.stepIndex > 0) {
      e.preventDefault();
      inspectRolloutStep(activeInspection.rolloutId, activeInspection.stepIndex - 1);
    } else if (e.key === "ArrowRight") {
      const r = getRollouts().find((ro) => ro.id === activeInspection.rolloutId);
      if (r && activeInspection.stepIndex < (r.history?.length || 0) - 1) {
        e.preventDefault();
        inspectRolloutStep(activeInspection.rolloutId, activeInspection.stepIndex + 1);
      }
    } else if (e.key === "Escape") {
      resetToPrompt();
    }
  }

  function bindEvents() {
    el("loadDemoBtn")?.addEventListener("click", loadDemoData);

    el("toggleConnBtn")?.addEventListener("click", () => {
      const shown = document.body?.classList?.toggle("show-connection");
      el("toggleConnBtn").setAttribute?.("aria-expanded", shown ? "true" : "false");
      el("toggleConnBtn").textContent = shown ? "Hide connection" : "Connect";
    });

    el("resetSlidersBtn")?.addEventListener("click", () => {
      const preset = getCurrentPreset();
      if (preset?.suggested_sampling) {
        applySuggestedSampling(preset.suggested_sampling);
        recomputeViews();
        el("statusMsg").textContent = `Sliders reset for "${preset.label}".`;
      }
    });

    el("prevStepBtn")?.addEventListener("click", () => {
      if (activeInspection?.source === "rollout" && activeInspection.stepIndex > 0) {
        inspectRolloutStep(activeInspection.rolloutId, activeInspection.stepIndex - 1);
      }
    });

    el("nextStepBtn")?.addEventListener("click", () => {
      if (activeInspection?.source === "rollout") {
        inspectRolloutStep(activeInspection.rolloutId, activeInspection.stepIndex + 1);
      }
    });

    el("backToPromptBtn")?.addEventListener("click", resetToPrompt);
    el("branchUndoBtn")?.addEventListener("click", undoBranchStep);
    el("branchResetBtn")?.addEventListener("click", resetToPrompt);
    document.addEventListener?.("keydown", handleKeydown);
  }

  function init(deps) {
    ({
      el,
      clearNode,
      formatToken,
      getRawTokens,
      setRawTokens,
      getRollouts,
      setRollouts,
      recomputeViews,
      getCurrentSliderParams,
      evaluateDistribution,
      applySuggestedSampling,
    } = deps);
    bindEvents();
  }

  return {
    init,
    isActive: () => isDemoMode,
    getActiveInspection: () => activeInspection,
    setUiMode,
    hasBranch,
    handlePanelTokenClick,
    inspectRolloutStep,
    clearInspection,
    clearInspectionIfRollout,
    loadDemoData,
  };
})();
