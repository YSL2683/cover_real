let _initializedDefaults = false;
let _pollStateSeq = 0;
let _lastAppliedPollSeq = 0;
let _pollInFlight = false;
let _pollTimer = null;
let _baseEvalHistSeq = 0;
let _lastAppliedHistSeq = 0;
let _rlEvalHistSeq = 0;
let _lastAppliedRlHistSeq = 0;
let _availableRuns = [];
let _availableRlCkpts = [];
let _poseGuideInitialized = false;

function scheduleNextPoll(delayMs = 600) {
  if (_pollTimer) clearTimeout(_pollTimer);
  _pollTimer = setTimeout(() => pollState(), delayMs);
}

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "tab-viewer") {
      dvOnTabActivated();
    } else {
      dvPause();
      if (btn.dataset.tab === "tab-base-eval") {
        refreshBaseEvalHistory();
      } else if (btn.dataset.tab === "tab-rl-eval") {
        refreshRlEvalHistory();
      }
    }
  });
});

function setAlert(msg, isError = false) {
  const bar = document.getElementById("alert-bar");
  bar.textContent = msg || "";
  bar.classList.toggle("error", Boolean(isError));
}

async function apiPost(url, body = {}) {
  try {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok || data.ok === false) {
      setAlert(data.error || `Request failed (${resp.status})`, true);
    } else {
      setAlert(`${url.split("/").pop()}: OK`);
    }
    await pollState({ force: true });
    return data;
  } catch (err) {
    setAlert(`Network error: ${err}`, true);
    return { ok: false, error: String(err) };
  }
}

function setWd(id, ok) {
  const el = document.getElementById(id);
  el.classList.toggle("on", Boolean(ok));
  el.classList.toggle("off", !ok);
}

function connectRobot() { apiPost("/api/robot/connect"); }

async function discoverCameras() {
  const res = await apiPost("/api/robot/discover_cameras");
  const box = document.getElementById("discovered-cams");
  if (res.cameras && res.cameras.length > 0) {
    box.textContent = res.cameras
      .map((c, i) => `[${i}] ${c.name} (${c.width}x${c.height}@${c.fps}) -> ${c.path}`)
      .join("\n");
  } else {
    box.textContent = "감지된 V4L2 카메라가 없습니다.";
  }
}

async function applyCameraConfig() {
  await apiPost("/api/robot/update_camera_config", {
    cam_key: "main",
    updates: {
      index_or_path: document.getElementById("cam-main-path").value.trim() || undefined,
      exposure: Number(document.getElementById("cam-main-exp").value),
    },
  });
  await apiPost("/api/robot/update_camera_config", {
    cam_key: "wrist",
    updates: {
      index_or_path: document.getElementById("cam-wrist-path").value.trim() || undefined,
      exposure: Number(document.getElementById("cam-wrist-exp").value),
    },
  });
}

function hfUpload() {
  apiPost("/api/robot/hf_upload", {
    repo_id: document.getElementById("hf-repo-id").value.trim(),
    token: document.getElementById("hf-token").value.trim() || null,
    private: document.getElementById("hf-private").checked,
  });
}

function startSimBatchDemo() {
  const n = Number(document.getElementById("sim-batch-count").value || 10);
  apiPost("/api/robot/demo_collect_sim_batch", { num_episodes: n });
}

function hfDownload() {
  apiPost("/api/compute/hf_download", {
    repo_id: document.getElementById("hf-repo-id").value.trim(),
    token: document.getElementById("hf-token").value.trim() || null,
  });
}

function hfUploadOnline() {
  apiPost("/api/compute/hf_upload_online", {
    repo_id: document.getElementById("hf-repo-id").value.trim(),
    token: document.getElementById("hf-token").value.trim() || null,
    private: document.getElementById("hf-private").checked,
  });
}

const _CUSTOM_PATH_SENTINEL = "__custom__";

function onPathSelectChange(id) {
  const sel = document.getElementById(id);
  const custom = document.getElementById(`${id}-custom`);
  if (!sel || !custom) return;
  const isCustom = sel.value === _CUSTOM_PATH_SENTINEL;
  custom.classList.toggle("hidden", !isCustom);
  if (isCustom) custom.focus();
}

function getSelectedPath(id) {
  const sel = document.getElementById(id);
  if (!sel) return undefined;
  if (sel.value === _CUSTOM_PATH_SENTINEL) {
    const custom = document.getElementById(`${id}-custom`);
    return custom ? custom.value.trim() || undefined : undefined;
  }
  return sel.value.trim() || undefined;
}

function _syncPathSelect(id, items, defaultVal) {
  const sel = document.getElementById(id);
  if (!sel) return;
  const options = [];
  const seen = new Set();

  (items || []).forEach((item) => {
    const val = typeof item === "string" ? item : item.path;
    if (!val || seen.has(val)) return;
    seen.add(val);
    const label =
      typeof item === "string"
        ? val
        : `${val} (${item.num_episodes ?? 0} eps · ${item.total_frames ?? 0} frames)`;
    options.push({ value: val, label });
  });

  const pinnedVal = sel.dataset.pinnedValue || "";
  if (pinnedVal && !seen.has(pinnedVal)) {
    options.unshift({ value: pinnedVal, label: pinnedVal });
    seen.add(pinnedVal);
  }
  if (defaultVal && !seen.has(defaultVal)) {
    options.unshift({ value: defaultVal, label: `${defaultVal} (기본값)` });
    seen.add(defaultVal);
  }
  options.push({ value: _CUSTOM_PATH_SENTINEL, label: "직접 입력..." });

  const sig = JSON.stringify(options);
  const defChanged = Boolean(defaultVal && sel.dataset.syncedDefault && sel.dataset.syncedDefault !== defaultVal);
  if (defaultVal) sel.dataset.syncedDefault = defaultVal;
  if (defChanged) delete sel.dataset.pinnedValue;
  if (sel.dataset.optionsSig === sig && !defChanged) return;
  const prev = sel.value;
  sel.dataset.optionsSig = sig;
  sel.innerHTML = options
    .map((o) => `<option value="${o.value.replace(/"/g, "&quot;")}">${o.label}</option>`)
    .join("");

  if (!defChanged && prev && (seen.has(prev) || prev === _CUSTOM_PATH_SENTINEL)) {
    sel.value = prev;
  } else if (defaultVal && seen.has(defaultVal)) {
    sel.value = defaultVal;
  } else if (options.length > 1) {
    sel.value = options[0].value;
  }
  onPathSelectChange(id);
}

function extractDatasetName(dsPath) {
  if (!dsPath) return "";
  const parts = String(dsPath).trim().replace(/[\\/]+$/, "").split(/[\\/]/).filter(Boolean);
  return parts.length > 0 ? parts[parts.length - 1] : "";
}

function setSelectOrInsert(selectId, value) {
  const sel = document.getElementById(selectId);
  if (!sel || !value) return;
  sel.dataset.pinnedValue = value;
  let opt = Array.from(sel.options).find((o) => o.value === value);
  if (!opt) {
    opt = document.createElement("option");
    opt.value = value;
    opt.textContent = value;
    const customOpt = Array.from(sel.options).find((o) => o.value === _CUSTOM_PATH_SENTINEL);
    if (customOpt) sel.insertBefore(opt, customOpt);
    else sel.appendChild(opt);
  }
  sel.value = value;
  onPathSelectChange(selectId);
}

function syncSavePathFromDataset(dsSelectId, saveSelectId, subdir) {
  const dsName = extractDatasetName(getSelectedPath(dsSelectId));
  if (!dsName) return;
  setSelectOrInsert(saveSelectId, `checkpoints/${dsName}/${subdir}`);
}

function onLaneDatasetChange() {
  onPathSelectChange("lane-dataset-dir");
  syncSavePathFromDataset("lane-dataset-dir", "lane-save-dir", "e2c");
}

function onBcDatasetChange() {
  onPathSelectChange("bc-dataset-dir");
  syncSavePathFromDataset("bc-dataset-dir", "bc-output-path", "base");
}

function updateNewRunPreview() {
  const prevEl = document.getElementById("rl-new-run-preview");
  if (!prevEl) return;
  const dsName = extractDatasetName(getSelectedPath("rl-dataset-dir")) || "piper_task";
  const rawLabel = (document.getElementById("rl-run-label")?.value || "").trim();
  const safeLabel = rawLabel
    .replace(/[^A-Za-z0-9._-]+/g, "_")
    .replace(/^[._-]+|[._-]+$/g, "")
    .slice(0, 48);
  const suffix = safeLabel ? `_${safeLabel}` : "";
  prevEl.textContent = `생성 경로: outputs/${dsName}/runs/<YYYYMMDD_HHMMSS>${suffix}`;
}

function _formatRunOptionLabel(run) {
  const eps = run.online_episodes ?? 0;
  const steps = Number(run.online_steps ?? 0).toLocaleString();
  const srPct = Math.round((run.best_ma_sr ?? 0) * 100);
  const bcStr = run.bc_ckpt_name ? ` · ${run.bc_ckpt_name}` : "";
  const legacyTag = run.is_legacy ? " [legacy]" : "";
  return `${run.task_name}/${run.name}${legacyTag} (${eps} eps · ${steps} steps · best SR ${srPct}%${bcStr})`;
}

function _syncRlResumeRunSelect(runs, workDirs, defaultWorkDir) {
  const sel = document.getElementById("rl-work-dir");
  if (!sel) return;
  const options = [];
  const seen = new Set();
  (runs || []).forEach((run) => {
    if (!run || !run.path || seen.has(run.path)) return;
    seen.add(run.path);
    options.push({ value: run.path, label: _formatRunOptionLabel(run) });
  });
  (workDirs || []).forEach((w) => {
    if (!w || seen.has(w)) return;
    seen.add(w);
    options.push({ value: w, label: w });
  });
  const pinnedVal = sel.dataset.pinnedValue || "";
  if (pinnedVal && !seen.has(pinnedVal)) {
    options.unshift({ value: pinnedVal, label: pinnedVal });
    seen.add(pinnedVal);
  }
  if (!options.length && defaultWorkDir) {
    options.push({ value: defaultWorkDir, label: `${defaultWorkDir} (기본값)` });
  }
  options.push({ value: _CUSTOM_PATH_SENTINEL, label: "직접 입력..." });

  const sig = JSON.stringify(options);
  if (sel.dataset.optionsSig === sig) {
    onRlResumeRunChange({ autoSyncDeps: false });
    return;
  }
  const prev = sel.value;
  sel.dataset.optionsSig = sig;
  sel.innerHTML = options
    .map((o) => `<option value="${o.value.replace(/"/g, "&quot;")}">${o.label}</option>`)
    .join("");
  if (prev && (seen.has(prev) || prev === _CUSTOM_PATH_SENTINEL)) {
    sel.value = prev;
  } else if (options.length > 1) {
    sel.value = options[0].value;
  }
  onPathSelectChange("rl-work-dir");
  onRlResumeRunChange({ autoSyncDeps: false });
}

function onRlRunModeChange() {
  const modeEl = document.getElementById("rl-run-mode");
  const newBox = document.getElementById("rl-new-run-box");
  const resBox = document.getElementById("rl-resume-run-box");
  const isResume = Boolean(modeEl && modeEl.value === "resume");
  if (newBox) newBox.classList.toggle("hidden", isResume);
  if (resBox) resBox.classList.toggle("hidden", !isResume);
  if (isResume) {
    onRlResumeRunChange({ autoSyncDeps: true });
  } else {
    updateNewRunPreview();
  }
}

function onRlResumeRunChange(opts = {}) {
  const autoSyncDeps = opts.autoSyncDeps !== undefined ? Boolean(opts.autoSyncDeps) : true;
  onPathSelectChange("rl-work-dir");
  const box = document.getElementById("rl-resume-meta-box");
  const selectedPath = getSelectedPath("rl-work-dir");
  const run = (_availableRuns || []).find((r) => r && r.path === selectedPath);
  if (!run) {
    if (box) {
      box.textContent = selectedPath
        ? `선택 경로: ${selectedPath} (run_meta.json 없음)`
        : "이어할 기존 실험 폴더를 선택하세요.";
      box.style.color = "";
    }
    return;
  }
  if (autoSyncDeps) {
    if (run.dataset_dir) setSelectOrInsert("rl-dataset-dir", run.dataset_dir);
    if (run.e2c_dir) setSelectOrInsert("rl-e2c-dir", run.e2c_dir);
    if (run.bc_ckpt) setSelectOrInsert("rl-bc-ckpt", run.bc_ckpt);
  }
  if (box) {
    const curBc = getSelectedPath("rl-bc-ckpt") || "";
    const curBcName = extractDatasetName(curBc);
    const curDsName = extractDatasetName(getSelectedPath("rl-dataset-dir"));
    const warns = [];
    if (run.bc_ckpt_name && curBcName && run.bc_ckpt_name !== curBcName) {
      warns.push(`BC 체크포인트 불일치 (기록=${run.bc_ckpt_name}, 선택=${curBcName})`);
    }
    if (run.dataset_name && curDsName && run.dataset_name !== curDsName) {
      warns.push(`Dataset 불일치 (기록=${run.dataset_name}, 선택=${curDsName})`);
    }
    const summary =
      `기록 정보: dataset=${run.dataset_name || "-"} · bc=${run.bc_ckpt_name || "-"} · ` +
      `e2c=${run.e2c_dir || "-"} · ${run.online_episodes} eps (${run.online_steps} steps)`;
    box.textContent = warns.length ? `${summary} · 경고: ${warns.join(" / ")}` : summary;
    box.style.color = warns.length ? "#f87171" : "";
  }
}

function onRlDatasetChange() {
  onPathSelectChange("rl-dataset-dir");
  const dsName = extractDatasetName(getSelectedPath("rl-dataset-dir"));
  if (!dsName) return;
  setSelectOrInsert("rl-e2c-dir", `checkpoints/${dsName}/e2c`);
  const bcSel = document.getElementById("rl-bc-ckpt");
  const basePt = `checkpoints/${dsName}/base/bc_policy.pt`;
  const legacyPt = `checkpoints/${dsName}/bc_policy.pt`;
  const hasLegacy = bcSel && Array.from(bcSel.options).some((o) => o.value === legacyPt);
  const hasBase = bcSel && Array.from(bcSel.options).some((o) => o.value === basePt);
  setSelectOrInsert("rl-bc-ckpt", !hasBase && hasLegacy ? legacyPt : basePt);
  updateNewRunPreview();
}

let eeNoiseScales = { posM: 0.05, rotDeg: 28.6479 };

function updateEeNoisePreview() {
  const el = document.getElementById("rl-ee-preview");
  if (!el) return;
  const warm = Math.max(0, Number(document.getElementById("rl-noise-scale")?.value || 0));
  const std = Math.max(0, Number(document.getElementById("rl-stddev")?.value || 0));
  const incRot = Boolean(document.getElementById("rl-ee-include-rot")?.checked);
  const fmt = (s) => {
    const pos = (s * eeNoiseScales.posM * 1000).toFixed(1);
    const rot = incRot ? `${(s * eeNoiseScales.rotDeg).toFixed(2)}°` : "없음";
    return `위치 ${pos} mm / 회전 ${rot}`;
  };
  el.textContent = `Warmup(균등 ±): ${fmt(warm)} | RL/TD3(가우시안 σ): ${fmt(std)}`;
}

function applyCoverEeNoisePreset() {
  const w = document.getElementById("rl-noise-scale");
  const s = document.getElementById("rl-stddev");
  if (w) w.value = 0.2;
  if (s) s.value = 0.05;
  updateEeNoisePreview();
}

function onNoiseSpaceChange() {
  const spaceEl = document.getElementById("rl-noise-space");
  const isEe = Boolean(spaceEl && spaceEl.value === "ee_ik");
  document.querySelectorAll(".ee-noise-field").forEach((el) => el.classList.toggle("hidden", !isEe));
  updateEeNoisePreview();
}

function applyConfigFieldsToForm(cfgObj) {
  if (!cfgObj) return;
  const algo = cfgObj.algo || {};
  if (algo.warmup_mode) document.getElementById("rl-warmup-mode").value = algo.warmup_mode;
  if (algo.warmup_pure_base_episodes !== undefined) document.getElementById("rl-pure-eps").value = algo.warmup_pure_base_episodes;
  if (algo.random_action_noise_scale !== undefined) document.getElementById("rl-noise-scale").value = algo.random_action_noise_scale;
  const nsEl = document.getElementById("rl-noise-space");
  if (nsEl && algo.action_noise_space) nsEl.value = algo.action_noise_space;
  const stdEl = document.getElementById("rl-stddev");
  if (stdEl && algo.stddev_max !== undefined) stdEl.value = algo.stddev_max;
  const incRotEl = document.getElementById("rl-ee-include-rot");
  if (incRotEl && algo.ee_noise_include_rotation !== undefined) incRotEl.checked = Boolean(algo.ee_noise_include_rotation);
  if (algo.ee_pos_scale_m !== undefined) eeNoiseScales.posM = Number(algo.ee_pos_scale_m);
  if (algo.ee_rot_scale_deg !== undefined) eeNoiseScales.rotDeg = Number(algo.ee_rot_scale_deg);
  onNoiseSpaceChange();
  if (algo.learning_starts !== undefined) document.getElementById("rl-learning-starts").value = algo.learning_starts;
  if (algo.target_utd !== undefined) document.getElementById("rl-utd").value = algo.target_utd;
  if (algo.e2c_mode) document.getElementById("rl-e2c-mode").value = algo.e2c_mode;
  if (algo.moving_avg_window !== undefined) document.getElementById("rl-ma-window").value = algo.moving_avg_window;
  const progEnEl = document.getElementById("rl-prog-enable");
  if (progEnEl && algo.progressive_exploration_enable !== undefined) {
    progEnEl.value = algo.progressive_exploration_enable ? "true" : "false";
  }
  const progStartEl = document.getElementById("rl-prog-start");
  if (progStartEl && algo.progressive_exploration_start_steps !== undefined) {
    progStartEl.value = algo.progressive_exploration_start_steps;
  }
  const progEndEl = document.getElementById("rl-prog-end");
  if (progEndEl && algo.progressive_exploration_end_steps !== undefined) {
    progEndEl.value = algo.progressive_exploration_end_steps;
  }
  const e2c = cfgObj.e2c || {};
  if (e2c.mode) document.getElementById("lane-mode").value = e2c.mode;
  if (e2c.z_dim !== undefined) document.getElementById("lane-zdim").value = e2c.z_dim;
  if (e2c.epochs !== undefined) document.getElementById("lane-epochs").value = e2c.epochs;
  const bc = cfgObj.bc || {};
  if (bc.steps !== undefined) document.getElementById("bc-steps").value = bc.steps;
  if (bc.batch_size !== undefined) document.getElementById("bc-batch").value = bc.batch_size;
  const beDdimEl = document.getElementById("base-eval-ddim");
  if (beDdimEl && bc.ddim_steps !== undefined) beDdimEl.value = bc.ddim_steps;
  const rlDdimEl = document.getElementById("rl-eval-ddim");
  if (rlDdimEl && bc.ddim_steps !== undefined) rlDdimEl.value = bc.ddim_steps;
  const wb = cfgObj.wandb || {};
  const laneWbEl = document.getElementById("lane-wandb-project");
  if (laneWbEl) laneWbEl.value = wb.e2c_project || "real_rl_e2c";
  const bcWbEl = document.getElementById("bc-wandb-project");
  if (bcWbEl) bcWbEl.value = wb.base_project || "real_rl_base";
  const rlWbEl = document.getElementById("rl-wandb-project");
  if (rlWbEl) rlWbEl.value = wb.residual_project || "real_rl_residual";
}

function onTrainConfigChange() {
  onPathSelectChange("train-config-path");
  const sel = document.getElementById("train-config-path");
  if (sel && sel.value !== _CUSTOM_PATH_SENTINEL) {
    applyTrainConfig();
  }
}

async function applyTrainConfig() {
  const cfgPath = getSelectedPath("train-config-path");
  if (!cfgPath) {
    setAlert("적용할 Config YAML 경로를 선택하거나 입력하세요.", true);
    return;
  }
  const res = await apiPost("/api/compute/set_config", { config_path: cfgPath });
  if (res && res.ok) {
    if (res.config) applyConfigFieldsToForm(res.config);
    setAlert(`Config 적용 완료: ${res.config_path} (task: ${res.task_name})`);
  }
}

async function applyDemoDatasetDir() {
  const val = getSelectedPath("demo-dataset-select");
  if (!val) {
    setAlert("저장할 데이터셋 경로나 태스크명을 입력하세요.", true);
    return;
  }
  const res = await apiPost("/api/robot/set_dataset_dir", { dataset_dir: val });
  if (res && res.ok) {
    const sel = document.getElementById("demo-dataset-select");
    const custom = document.getElementById("demo-dataset-select-custom");
    if (custom) custom.value = "";
    if (sel) {
      sel.dataset.optionsSig = "";
      sel.dataset.syncedDefault = "";
      sel.innerHTML = "";
    }
    await pollState({ force: true });
  }
}

function _optInput(id) {
  const el = document.getElementById(id);
  return el ? el.value.trim() || undefined : undefined;
}

function startLaneTrain() {
  apiPost("/api/compute/train_lane_start", {
    config_path: getSelectedPath("train-config-path"),
    mode: document.getElementById("lane-mode").value,
    z_dim: Number(document.getElementById("lane-zdim").value),
    epochs: Number(document.getElementById("lane-epochs").value),
    dataset_dir: getSelectedPath("lane-dataset-dir"),
    save_dir: getSelectedPath("lane-save-dir"),
    wandb_project: _optInput("lane-wandb-project"),
    wandb_name: _optInput("lane-wandb-name"),
  });
}

function startBcTrain() {
  apiPost("/api/compute/train_bc_start", {
    config_path: getSelectedPath("train-config-path"),
    steps: Number(document.getElementById("bc-steps").value),
    batch_size: Number(document.getElementById("bc-batch").value),
    dataset_dir: getSelectedPath("bc-dataset-dir"),
    output_path: getSelectedPath("bc-output-path"),
    wandb_project: _optInput("bc-wandb-project"),
    wandb_name: _optInput("bc-wandb-name"),
  });
}

async function startLearner() {
  const runModeEl = document.getElementById("rl-run-mode");
  const runMode = runModeEl ? runModeEl.value : "new";
  const isResume = runMode === "resume";
  const runLabel = !isResume ? _optInput("rl-run-label") : undefined;
  const workDir = isResume ? getSelectedPath("rl-work-dir") : undefined;
  const res = await apiPost("/api/compute/learner_start", {
    config_path: getSelectedPath("train-config-path"),
    run_mode: runMode,
    resume: isResume,
    run_label: runLabel,
    warmup_mode: document.getElementById("rl-warmup-mode").value,
    warmup_pure_base_episodes: Number(document.getElementById("rl-pure-eps").value),
    random_action_noise_scale: Number(document.getElementById("rl-noise-scale").value),
    action_noise_space: document.getElementById("rl-noise-space")?.value || "ee_ik",
    stddev: Number(document.getElementById("rl-stddev")?.value || 0.05),
    ee_noise_include_rotation: Boolean(document.getElementById("rl-ee-include-rot")?.checked),
    learning_starts: Number(document.getElementById("rl-learning-starts").value),
    target_utd: Number(document.getElementById("rl-utd").value),
    e2c_mode: document.getElementById("rl-e2c-mode").value,
    moving_avg_window: Number(document.getElementById("rl-ma-window").value),
    progressive_exploration_enable: document.getElementById("rl-prog-enable").value === "true",
    progressive_exploration_start_steps: Number(document.getElementById("rl-prog-start").value),
    progressive_exploration_end_steps: Number(document.getElementById("rl-prog-end").value),
    progressive_exploration_granularity: "episode",
    dataset_dir: getSelectedPath("rl-dataset-dir"),
    bc_ckpt: getSelectedPath("rl-bc-ckpt"),
    e2c_dir: getSelectedPath("rl-e2c-dir"),
    work_dir: workDir,
    wandb_project: _optInput("rl-wandb-project"),
    wandb_name: _optInput("rl-wandb-name"),
  });
  if (res && res.ok && res.work_dir) {
    setAlert(`Learner 시작 (${isResume ? "이어하기" : "새 실험"}): ${res.work_dir}`);
  }
}

function applyLiveWarmup(forceFinish) {
  apiPost("/api/compute/learner_set_warmup", {
    warmup_mode: document.getElementById("rl-warmup-mode").value,
    warmup_pure_base_episodes: Number(document.getElementById("rl-pure-eps").value),
    random_action_noise_scale: Number(document.getElementById("rl-noise-scale").value),
    action_noise_space: document.getElementById("rl-noise-space")?.value || "ee_ik",
    stddev: Number(document.getElementById("rl-stddev")?.value || 0.05),
    ee_noise_include_rotation: Boolean(document.getElementById("rl-ee-include-rot")?.checked),
    progressive_exploration_enable: document.getElementById("rl-prog-enable").value === "true",
    progressive_exploration_start_steps: Number(document.getElementById("rl-prog-start").value),
    progressive_exploration_end_steps: Number(document.getElementById("rl-prog-end").value),
    progressive_exploration_granularity: "episode",
    force_finish_warmup: Boolean(forceFinish),
  });
}

async function loadBaseEval() {
  const ckptPath = getSelectedPath("base-eval-ckpt");
  if (!ckptPath) {
    setAlert("불러올 Base BC 체크포인트 경로를 선택하거나 입력하세요.", true);
    return;
  }
  const ddimRaw = Number(document.getElementById("base-eval-ddim").value);
  const maxRaw = Number(document.getElementById("base-eval-max-steps").value);
  const res = await apiPost("/api/robot/base_eval_load", {
    ckpt_path: ckptPath,
    ddim_steps: ddimRaw > 0 ? ddimRaw : undefined,
    max_steps: maxRaw > 0 ? maxRaw : undefined,
    fp16: document.getElementById("base-eval-fp16").checked,
  });
  if (res && res.ok) {
    const hSel = document.getElementById("base-eval-history-ckpt");
    if (hSel) {
      const targetStem = _ckptStem(ckptPath);
      let opt = Array.from(hSel.options).find(
        (o) => o.value === ckptPath || (targetStem && _ckptStem(o.value) === targetStem)
      );
      if (!opt) {
        opt = document.createElement("option");
        opt.value = ckptPath;
        opt.textContent = targetStem || ckptPath;
        hSel.appendChild(opt);
      }
      hSel.value = opt.value;
    }
    refreshBaseEvalHistory();
  }
}

function unloadBaseEval() { apiPost("/api/robot/base_eval_unload"); }

function startBaseEval() {
  const maxRaw = Number(document.getElementById("base-eval-max-steps").value);
  const recEl = document.getElementById("base-eval-record-video");
  apiPost("/api/robot/base_eval_start", {
    max_steps: maxRaw > 0 ? maxRaw : undefined,
    record_video: recEl ? recEl.checked : true,
  });
}

function _escHtml(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function _ckptStem(p) {
  return String(p || "").split(/[\\/]/).pop().replace(/\.[^.]+$/, "");
}

function _syncBaseEvalHistorySelect(evalVideoCkpts, allCkptPaths, loadedCkpt) {
  const sel = document.getElementById("base-eval-history-ckpt");
  if (!sel) return;
  const stemToPath = new Map();
  const sortedPaths = Array.from(new Set(allCkptPaths || [])).filter(Boolean).sort();
  sortedPaths.forEach((p) => {
    const st = _ckptStem(p);
    if (st && !stemToPath.has(st)) {
      stemToPath.set(st, p);
    }
  });
  const vidSet = new Set(
    (evalVideoCkpts || []).map((v) => String(v || "").trim()).filter(Boolean)
  );
  vidSet.forEach((dirName) => {
    if (!stemToPath.has(dirName)) {
      stemToPath.set(dirName, dirName);
    }
  });

  const entries = Array.from(stemToPath.entries()).map(([stem, value]) => ({
    stem,
    value,
    hasVideo: vidSet.has(stem),
  }));
  entries.sort((a, b) => {
    if (a.hasVideo !== b.hasVideo) return a.hasVideo ? -1 : 1;
    return a.stem.localeCompare(b.stem);
  });

  const options = entries.length > 0
    ? entries.map((e) => ({
        value: e.value,
        label: e.hasVideo ? `${e.stem} [영상 있음]` : e.stem,
        stem: e.stem,
        hasVideo: e.hasVideo,
      }))
    : [{ value: "", label: "(체크포인트 없음)", stem: "", hasVideo: false }];

  const sig = JSON.stringify(options.map((o) => [o.value, o.label]));
  if (sel.dataset.optionsSig === sig) return;
  const prev = sel.value;
  sel.dataset.optionsSig = sig;
  sel.innerHTML = options
    .map((o) => `<option value="${_escHtml(o.value)}">${_escHtml(o.label)}</option>`)
    .join("");

  const validValues = new Set(options.map((o) => o.value));
  const loadedStem = _ckptStem(loadedCkpt);
  const loadedMatch = loadedStem ? options.find((o) => o.stem === loadedStem) : null;
  const firstVideoMatch = options.find((o) => o.hasVideo);
  if (prev && validValues.has(prev)) {
    sel.value = prev;
  } else if (loadedMatch) {
    sel.value = loadedMatch.value;
  } else if (firstVideoMatch) {
    sel.value = firstVideoMatch.value;
  } else {
    sel.value = options[0].value;
  }
}

function renderBaseEvalHistory(be) {
  if (!be) return;
  const beSrEl = document.getElementById("base-eval-sr");
  if (beSrEl) beSrEl.textContent = `${Math.round((be.success_rate || 0) * 100)}%`;
  const beTrialsEl = document.getElementById("base-eval-trials");
  if (beTrialsEl) beTrialsEl.textContent = `${be.num_successes || 0} / ${be.num_episodes || 0}`;
  const beHistDirEl = document.getElementById("base-eval-history-dir");
  if (beHistDirEl) {
    beHistDirEl.textContent = be.history_dir ? `기준 폴더: ${be.history_dir}` : "체크포인트 미지정";
  }
  const beVidEl = document.getElementById("base-eval-last-video");
  if (beVidEl) {
    beVidEl.textContent = be.last_video_path ? `최근 저장 영상: ${be.last_video_path}` : "최근 저장 영상: 없음";
  }
  const beHistBody = document.getElementById("base-eval-history-body");
  if (beHistBody) {
    beHistBody.innerHTML = (be.history || [])
      .slice()
      .reverse()
      .map(
        (item) =>
          `<tr><td>${item.trial ?? "-"}</td><td>${_escHtml(item.ckpt || "-")}</td><td>${item.ddim_steps ?? "-"}</td>` +
          `<td>${_escHtml(item.outcome || "-")}</td><td>${item.steps ?? "-"}</td>` +
          `<td>${item.avg_infer_ms != null ? Number(item.avg_infer_ms).toFixed(1) : "-"}</td>` +
          `<td>${item.avg_chunk_ms != null ? Number(item.avg_chunk_ms).toFixed(1) : "-"}</td>` +
          `<td>${_escHtml(item.video_path ? item.video_path.split("/").pop() : "-")}</td></tr>`
      )
      .join("");
  }
}

async function refreshBaseEvalHistory() {
  const sel = document.getElementById("base-eval-history-ckpt");
  const ckptPath = (sel ? sel.value : "") || "";
  const mySeq = ++_baseEvalHistSeq;
  try {
    const url = ckptPath
      ? `/api/robot/base_eval_history?ckpt_path=${encodeURIComponent(ckptPath)}`
      : "/api/robot/base_eval_history";
    const resp = await fetch(url);
    if (!resp.ok || mySeq < _lastAppliedHistSeq) return;
    const res = await resp.json();
    if (mySeq < _lastAppliedHistSeq || !res || res.ok === false) return;
    _lastAppliedHistSeq = mySeq;
    renderBaseEvalHistory(res);
  } catch (_) {
    // ignore transient fetch errors
  }
}

function onBaseEvalHistoryCkptChange() {
  refreshBaseEvalHistory();
}

function judgeBaseEval(outcome) { apiPost("/api/robot/base_eval_judge", { outcome }); }

function rlEvalIsActive() {
  const panel = document.getElementById("tab-rl-eval");
  return Boolean(panel && panel.classList.contains("active"));
}

function _rlCkptDirKey(p) {
  const raw = String(p || "").trim();
  if (!raw) return "";
  if (!raw.includes("/") && !raw.includes("\\")) {
    const stem = raw.endsWith(".pt") ? raw.slice(0, -3).trim() : raw;
    return stem.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^[._]+|[._]+$/g, "");
  }
  const parts = raw.replace(/\\/g, "/").split("/").filter(Boolean);
  const file = parts.pop() || "";
  const stem = file.replace(/\.[^.]+$/, "").trim();
  const parent = parts.pop() || "";
  const grand = parts.pop() || "";
  let label = stem;
  if (parent === "checkpoints" && grand) label = `${grand}__${stem}`;
  else if (parent) label = `${parent}__${stem}`;
  return label.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^[._]+|[._]+$/g, "");
}

function _syncAutoOptionalSelect(id, items, autoLabel) {
  const sel = document.getElementById(id);
  if (!sel) return;
  const options = [{ value: "", label: autoLabel }];
  const seen = new Set([""]);
  (items || []).forEach((item) => {
    const val = typeof item === "string" ? item : item.path;
    if (!val || seen.has(val)) return;
    seen.add(val);
    const label =
      typeof item === "string"
        ? val
        : `${val} (${item.num_episodes ?? 0} eps · ${item.total_frames ?? 0} frames)`;
    options.push({ value: val, label });
  });
  const pinnedVal = sel.dataset.pinnedValue || "";
  if (pinnedVal && !seen.has(pinnedVal)) {
    options.push({ value: pinnedVal, label: pinnedVal });
    seen.add(pinnedVal);
  }
  options.push({ value: _CUSTOM_PATH_SENTINEL, label: "직접 입력..." });
  const sig = JSON.stringify(options);
  if (sel.dataset.optionsSig === sig) return;
  const prev = sel.value;
  sel.dataset.optionsSig = sig;
  sel.innerHTML = options
    .map((o) => `<option value="${_escHtml(o.value)}">${_escHtml(o.label)}</option>`)
    .join("");
  if (prev && (seen.has(prev) || prev === _CUSTOM_PATH_SENTINEL)) {
    sel.value = prev;
  } else {
    sel.value = "";
  }
  onPathSelectChange(id);
}

function _syncRlEvalCkptSelect(serverCkpts, localCkpts, defaultPath) {
  const sel = document.getElementById("rl-eval-ckpt");
  if (!sel) return;
  const merged = new Map();
  (serverCkpts || []).forEach((c) => {
    if (c && c.path && !merged.has(c.path)) merged.set(c.path, c);
  });
  (localCkpts || []).forEach((c) => {
    if (c && c.path && !merged.has(c.path)) merged.set(c.path, c);
  });
  _availableRlCkpts = Array.from(merged.values());

  const options = _availableRlCkpts.map((c) => {
    const stepsPart = c.online_steps != null ? `${Number(c.online_steps).toLocaleString()} steps` : "";
    const srPart = c.best_ma_sr != null ? `best ${Math.round(Number(c.best_ma_sr) * 100)}%` : "";
    const metaParts = [stepsPart, srPart].filter(Boolean).join(" · ");
    const prefix = c.task_name && c.run_name ? `${c.task_name}/${c.run_name}/${c.ckpt_name || ""}` : c.path;
    const label = metaParts ? `${prefix} (${metaParts})` : prefix;
    return { value: c.path, label };
  });
  const seen = new Set(options.map((o) => o.value));
  const pinnedVal = sel.dataset.pinnedValue || "";
  if (pinnedVal && !seen.has(pinnedVal)) {
    options.unshift({ value: pinnedVal, label: pinnedVal });
    seen.add(pinnedVal);
  }
  if (defaultPath && !seen.has(defaultPath)) {
    options.unshift({ value: defaultPath, label: `${defaultPath} (기본값)` });
    seen.add(defaultPath);
  }
  options.push({ value: _CUSTOM_PATH_SENTINEL, label: "직접 입력..." });

  const sig = JSON.stringify(options);
  if (sel.dataset.optionsSig === sig) return;
  const prev = sel.value;
  sel.dataset.optionsSig = sig;
  sel.innerHTML = options
    .map((o) => `<option value="${_escHtml(o.value)}">${_escHtml(o.label)}</option>`)
    .join("");
  if (prev && (seen.has(prev) || prev === _CUSTOM_PATH_SENTINEL)) {
    sel.value = prev;
  } else if (defaultPath && seen.has(defaultPath)) {
    sel.value = defaultPath;
  } else if (options.length > 1) {
    sel.value = options[0].value;
  }
  onPathSelectChange("rl-eval-ckpt");
  if (!sel.dataset.rlAutoSynced && sel.value && sel.value !== _CUSTOM_PATH_SENTINEL) {
    sel.dataset.rlAutoSynced = "1";
    onRlEvalCkptChange(false);
  }
}

function onRlEvalCkptChange(userTriggered = true) {
  onPathSelectChange("rl-eval-ckpt");
  const ckptPath = getSelectedPath("rl-eval-ckpt");
  if (!ckptPath) return;
  const meta = (_availableRlCkpts || []).find((c) => c && c.path === ckptPath);
  const bcSel = document.getElementById("rl-eval-bc-ckpt");
  const dsSel = document.getElementById("rl-eval-dataset-dir");
  if (meta) {
    if (bcSel && meta.bc_ckpt && (userTriggered || !bcSel.value)) {
      setSelectOrInsert("rl-eval-bc-ckpt", meta.bc_ckpt);
    } else if (bcSel && !meta.bc_ckpt && userTriggered) {
      delete bcSel.dataset.pinnedValue;
      bcSel.value = "";
      onPathSelectChange("rl-eval-bc-ckpt");
    }
    if (dsSel && meta.dataset_dir && (userTriggered || !dsSel.value)) {
      setSelectOrInsert("rl-eval-dataset-dir", meta.dataset_dir);
    } else if (dsSel && !meta.dataset_dir && userTriggered) {
      delete dsSel.dataset.pinnedValue;
      dsSel.value = "";
      onPathSelectChange("rl-eval-dataset-dir");
    }
  }
}

function _syncRlEvalHistorySelect(evalVideoCkpts, allCkptObjs, loadedCkpt) {
  const sel = document.getElementById("rl-eval-history-ckpt");
  if (!sel) return;
  const keyToEntry = new Map();
  (allCkptObjs || []).forEach((c) => {
    const p = typeof c === "string" ? c : c && c.path;
    if (!p) return;
    const key = _rlCkptDirKey(p);
    if (!key || keyToEntry.has(key)) return;
    const labelBase = typeof c === "object" && c.run_name && c.ckpt_name ? `${c.run_name}/${c.ckpt_name}` : p;
    keyToEntry.set(key, { key, value: p, labelBase });
  });
  const vidSet = new Set((evalVideoCkpts || []).map((v) => String(v || "").trim()).filter(Boolean));
  vidSet.forEach((dirName) => {
    if (!keyToEntry.has(dirName)) {
      keyToEntry.set(dirName, { key: dirName, value: dirName, labelBase: dirName });
    }
  });

  const entries = Array.from(keyToEntry.values()).map((e) => ({
    ...e,
    hasVideo: vidSet.has(e.key),
  }));
  entries.sort((a, b) => {
    if (a.hasVideo !== b.hasVideo) return a.hasVideo ? -1 : 1;
    return a.key.localeCompare(b.key);
  });

  const options = entries.length > 0
    ? entries.map((e) => ({
        value: e.value,
        key: e.key,
        hasVideo: e.hasVideo,
        label: e.hasVideo ? `${e.labelBase} [영상 있음]` : e.labelBase,
      }))
    : [{ value: "", key: "", hasVideo: false, label: "(RL 체크포인트 없음)" }];

  const sig = JSON.stringify(options.map((o) => [o.value, o.label]));
  if (sel.dataset.optionsSig === sig) return;
  const prev = sel.value;
  sel.dataset.optionsSig = sig;
  sel.innerHTML = options
    .map((o) => `<option value="${_escHtml(o.value)}">${_escHtml(o.label)}</option>`)
    .join("");
  const validValues = new Set(options.map((o) => o.value));
  const loadedKey = _rlCkptDirKey(loadedCkpt);
  const loadedMatch = loadedKey ? options.find((o) => o.key === loadedKey) : null;
  const firstVideoMatch = options.find((o) => o.hasVideo);
  if (prev && validValues.has(prev)) {
    sel.value = prev;
  } else if (loadedMatch) {
    sel.value = loadedMatch.value;
  } else if (firstVideoMatch) {
    sel.value = firstVideoMatch.value;
  } else {
    sel.value = options[0].value;
  }
}

function renderRlEvalHistory(re) {
  if (!re) return;
  const srEl = document.getElementById("rl-eval-sr");
  if (srEl) srEl.textContent = `${Math.round((re.success_rate || 0) * 100)}%`;
  const trEl = document.getElementById("rl-eval-trials");
  if (trEl) trEl.textContent = `${re.num_successes || 0} / ${re.num_episodes || 0}`;
  const dirEl = document.getElementById("rl-eval-history-dir");
  if (dirEl) {
    dirEl.textContent = re.history_dir ? `기준 폴더: ${re.history_dir}` : "체크포인트 미지정";
  }
  const vidEl = document.getElementById("rl-eval-last-video");
  if (vidEl) {
    vidEl.textContent = re.last_video_path ? `최근 저장 영상: ${re.last_video_path}` : "최근 저장 영상: 없음";
  }
  const bodyEl = document.getElementById("rl-eval-history-body");
  if (bodyEl) {
    bodyEl.innerHTML = (re.history || [])
      .slice()
      .reverse()
      .map(
        (item) =>
          `<tr><td>${item.trial ?? "-"}</td><td>${_escHtml(item.ckpt || "-")}</td><td>${item.ddim_steps ?? "-"}</td>` +
          `<td>${_escHtml(item.outcome || "-")}</td><td>${item.steps ?? "-"}</td>` +
          `<td>${item.avg_infer_ms != null ? Number(item.avg_infer_ms).toFixed(1) : "-"}</td>` +
          `<td>${item.avg_res_ms != null ? Number(item.avg_res_ms).toFixed(1) : "-"}</td>` +
          `<td>${item.avg_chunk_ms != null ? Number(item.avg_chunk_ms).toFixed(1) : "-"}</td>` +
          `<td>${_escHtml(item.video_path ? item.video_path.split("/").pop() : "-")}</td></tr>`
      )
      .join("");
  }
}

async function refreshRlEvalHistory() {
  const sel = document.getElementById("rl-eval-history-ckpt");
  const ckptPath = (sel ? sel.value : "") || "";
  const mySeq = ++_rlEvalHistSeq;
  try {
    const url = ckptPath
      ? `/api/robot/rl_eval_history?ckpt_path=${encodeURIComponent(ckptPath)}`
      : "/api/robot/rl_eval_history";
    const resp = await fetch(url);
    if (!resp.ok || mySeq < _lastAppliedRlHistSeq) return;
    const res = await resp.json();
    if (mySeq < _lastAppliedRlHistSeq || !res || res.ok === false) return;
    _lastAppliedRlHistSeq = mySeq;
    renderRlEvalHistory(res);
  } catch (_) {
    // ignore transient fetch errors
  }
}

function onRlEvalHistoryCkptChange() {
  refreshRlEvalHistory();
}

async function loadRlEval() {
  const rlCkptPath = getSelectedPath("rl-eval-ckpt");
  if (!rlCkptPath) {
    setAlert("불러올 RL 체크포인트 경로를 선택하거나 입력하세요.", true);
    return;
  }
  const ddimRaw = Number(document.getElementById("rl-eval-ddim").value);
  const maxRaw = Number(document.getElementById("rl-eval-max-steps").value);
  const res = await apiPost("/api/robot/rl_eval_load", {
    rl_ckpt_path: rlCkptPath,
    bc_ckpt_path: getSelectedPath("rl-eval-bc-ckpt") || undefined,
    dataset_dir: getSelectedPath("rl-eval-dataset-dir") || undefined,
    ddim_steps: ddimRaw > 0 ? ddimRaw : undefined,
    max_steps: maxRaw > 0 ? maxRaw : undefined,
    fp16: document.getElementById("rl-eval-fp16").checked,
  });
  if (res && res.ok) {
    const hSel = document.getElementById("rl-eval-history-ckpt");
    if (hSel) {
      const targetKey = _rlCkptDirKey(rlCkptPath);
      let opt = Array.from(hSel.options).find(
        (o) => o.value === rlCkptPath || (targetKey && _rlCkptDirKey(o.value) === targetKey)
      );
      if (!opt) {
        opt = document.createElement("option");
        opt.value = rlCkptPath;
        opt.textContent = targetKey || rlCkptPath;
        hSel.appendChild(opt);
      }
      hSel.value = opt.value;
    }
    refreshRlEvalHistory();
  }
}

function unloadRlEval() { apiPost("/api/robot/rl_eval_unload"); }

function startRlEval() {
  const maxRaw = Number(document.getElementById("rl-eval-max-steps").value);
  const recEl = document.getElementById("rl-eval-record-video");
  apiPost("/api/robot/rl_eval_start", {
    max_steps: maxRaw > 0 ? maxRaw : undefined,
    record_video: recEl ? recEl.checked : true,
  });
}

function judgeRlEval(outcome) { apiPost("/api/robot/rl_eval_judge", { outcome }); }

function connectActorToLearner() {
  apiPost("/api/robot/rl_connect_learner", {
    host: document.getElementById("rl-learner-host").value.trim() || undefined,
  });
}

function startRollout(kind) {
  const body = { rollout_kind: kind };
  if (kind === "eval") {
    const recEl = document.getElementById("rl-mid-eval-record-video");
    body.record_video = recEl ? recEl.checked : true;
  }
  apiPost("/api/robot/rl_start_episode", body);
}
function judgeEpisode(outcome) { apiPost("/api/robot/rl_judge", { outcome }); }

function _ckptStemKey(ckptPath) {
  const raw = String(ckptPath || "").trim();
  if (!raw) return "";
  const base = raw.split(/[\\/]/).pop() || "";
  const stem = base.replace(/\.[^.]+$/, "").trim();
  return stem.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^[._]+|[._]+$/g, "");
}

function _resolveCheckpointBaseEval(lr, r) {
  const summaries = (r && r.base_eval && r.base_eval.summaries_by_ckpt) || {};
  const targetCkpt = (lr && lr.connected && (lr.bc_ckpt_name || lr.bc_ckpt))
    ? (lr.bc_ckpt_name || lr.bc_ckpt)
    : (getSelectedPath("rl-bc-ckpt") || (lr && (lr.bc_ckpt_name || lr.bc_ckpt)) || "");
  const key = _ckptStemKey(targetCkpt);
  if (!key) return null;
  const rec = summaries[key];
  if (rec && Number(rec.num_episodes || 0) > 0) return rec;
  return null;
}

function drawSuccessChart(history, refBaselineSr = null, currentOnlineSteps = 0, evalRounds = []) {
  const metaEl = document.getElementById("sr-chart-meta");
  const curSteps = Number(currentOnlineSteps || 0);
  const nEvalRounds = Array.isArray(evalRounds) ? evalRounds.length : 0;
  if (metaEl) {
    const evalTag = nEvalRounds > 0 ? ` · RL Eval ${nEvalRounds}라운드 (◆)` : "";
    if (history && history.length > 0) {
      const firstStep = Number(history[0].online_steps || 0);
      const lastStep = Number(history[history.length - 1].online_steps || 0);
      const shownSteps = Math.max(curSteps, lastStep);
      metaEl.textContent =
        `Online Steps: ${shownSteps.toLocaleString()} · ` +
        `표시 구간: ${firstStep.toLocaleString()} → ${lastStep.toLocaleString()} steps (${history.length} eps)${evalTag}`;
    } else {
      metaEl.textContent = `Online Steps: ${curSteps.toLocaleString()}${evalTag}`;
    }
  }

  const canvas = document.getElementById("sr-chart");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const padL = 36, padR = 12, padT = 14, padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const yFor = (v) => padT + plotH * (1 - Math.max(0, Math.min(1, v)));

  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  ctx.textAlign = "left";
  [0, 0.25, 0.5, 0.75, 1.0].forEach((yVal) => {
    const y = padT + plotH * (1 - yVal);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px sans-serif";
    ctx.fillText(`${Math.round(yVal * 100)}%`, 4, y + 3);
  });

  if (refBaselineSr != null && Number.isFinite(Number(refBaselineSr))) {
    const refVal = Number(refBaselineSr);
    const refY = yFor(refVal);
    ctx.save();
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, refY);
    ctx.lineTo(W - padR, refY);
    ctx.stroke();
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "10px sans-serif";
    const label = `Base ${Math.round(refVal * 100)}%`;
    ctx.fillText(label, W - padR - 54, Math.max(padT + 10, refY - 4));
    ctx.restore();
  }

  if (!history || history.length === 0) {
    ctx.fillStyle = "#64748b";
    ctx.font = "12px sans-serif";
    ctx.fillText("아직 기록된 RL 에피소드가 없습니다.", padL + 20, H / 2);
    return;
  }

  const n = history.length;
  const xFor = (i) => (n === 1 ? padL + plotW / 2 : padL + (i / (n - 1)) * plotW);

  const axisY = padT + plotH;
  const tickIndices = [];
  if (n <= 5) {
    for (let i = 0; i < n; i += 1) tickIndices.push(i);
  } else {
    for (let k = 0; k < 5; k += 1) {
      const idx = Math.round((k * (n - 1)) / 4);
      if (tickIndices[tickIndices.length - 1] !== idx) tickIndices.push(idx);
    }
  }
  ctx.save();
  ctx.strokeStyle = "#334155";
  ctx.fillStyle = "#94a3b8";
  ctx.font = "10px sans-serif";
  ctx.lineWidth = 1;
  tickIndices.forEach((idx, pos) => {
    const x = xFor(idx);
    const val = Number(history[idx].online_steps || 0);
    const lbl = val >= 10000 ? `${(val / 1000).toFixed(1)}k` : val.toLocaleString();
    ctx.beginPath();
    ctx.moveTo(x, axisY);
    ctx.lineTo(x, axisY + 4);
    ctx.stroke();
    if (n > 1 && pos === 0) ctx.textAlign = "left";
    else if (n > 1 && pos === tickIndices.length - 1) ctx.textAlign = "right";
    else ctx.textAlign = "center";
    ctx.fillText(lbl, x, axisY + 14);
  });
  ctx.textAlign = "center";
  ctx.fillStyle = "#64748b";
  ctx.fillText("Online Steps", padL + plotW / 2, H - 4);
  ctx.restore();

  const drawLine = (key, color, dashed = false) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    if (dashed) ctx.setLineDash([4, 4]);
    ctx.beginPath();
    history.forEach((ep, i) => {
      const x = xFor(i);
      const y = yFor(Number(ep[key] || 0));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  };

  if (refBaselineSr == null && history.some((ep) => Number(ep.baseline_sr || 0) > 0)) {
    drawLine("baseline_sr", "#94a3b8", true);
  }
  drawLine("moving_avg_sr", "#10b981", false);

  const firstEvalIdx = history.findIndex((ep) => ep.mode === "eval");
  if (firstEvalIdx >= 0) {
    ctx.save();
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 3]);
    ctx.beginPath();
    for (let i = firstEvalIdx; i < history.length; i += 1) {
      const x = xFor(i);
      const y = yFor(Number(history[i].eval_sr || 0));
      if (i === firstEvalIdx) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    const lastEvVal = Number(history[history.length - 1].eval_sr || 0);
    ctx.fillStyle = "#38bdf8";
    ctx.font = "10px sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(`Eval ${Math.round(lastEvVal * 100)}%`, W - padR, Math.max(padT + 10, yFor(lastEvVal) - 4));
    ctx.restore();
  }

  history.forEach((ep, i) => {
    const x = xFor(i);
    const y = yFor(ep.success ? 1 : 0);
    if (ep.mode === "eval") {
      const rDia = 4.5;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(x, y - rDia);
      ctx.lineTo(x + rDia, y);
      ctx.lineTo(x, y + rDia);
      ctx.lineTo(x - rDia, y);
      ctx.closePath();
      ctx.fillStyle = ep.success ? "#38bdf8" : "#f87171";
      ctx.fill();
      ctx.strokeStyle = "#e0f2fe";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.restore();
    } else if (ep.mode === "base_eval") {
      ctx.fillStyle = ep.success ? "#cbd5e1" : "#f87171";
      ctx.fillRect(x - 3, y - 3, 6, 6);
    } else {
      ctx.fillStyle = ep.success ? "#34d399" : "#f87171";
      ctx.beginPath();
      ctx.arc(x, y, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  });
}

function syncPoseGuideUi(pg, forceFields = false) {
  if (!pg) return;
  const angEl = document.getElementById("pose-guide-angle");
  if (angEl && pg.angle_deg != null) {
    angEl.textContent = Number(pg.angle_deg).toFixed(0);
  }
  const activeId = document.activeElement ? document.activeElement.id : "";
  const shouldSet = (id) => forceFields || !_poseGuideInitialized || activeId !== id;

  const enEl = document.getElementById("pg-enabled");
  if (enEl && pg.enabled !== undefined && shouldSet("pg-enabled")) {
    enEl.checked = Boolean(pg.enabled);
  }
  const cxEl = document.getElementById("pg-cx");
  if (cxEl && pg.cx !== undefined && shouldSet("pg-cx")) cxEl.value = pg.cx;
  const cyEl = document.getElementById("pg-cy");
  if (cyEl && pg.cy !== undefined && shouldSet("pg-cy")) cyEl.value = pg.cy;
  const lenEl = document.getElementById("pg-length");
  if (lenEl && pg.length !== undefined && shouldSet("pg-length")) lenEl.value = pg.length;
  const widEl = document.getElementById("pg-width");
  if (widEl && pg.width !== undefined && shouldSet("pg-width")) widEl.value = pg.width;
  _poseGuideInitialized = true;
}

async function updatePoseGuide() {
  const enEl = document.getElementById("pg-enabled");
  const cxEl = document.getElementById("pg-cx");
  const cyEl = document.getElementById("pg-cy");
  const lenEl = document.getElementById("pg-length");
  const widEl = document.getElementById("pg-width");
  const res = await apiPost("/api/robot/pose_guide_set", {
    enabled: enEl ? Boolean(enEl.checked) : true,
    cx: cxEl ? Number(cxEl.value) : 100,
    cy: cyEl ? Number(cyEl.value) : 75,
    length: lenEl ? Number(lenEl.value) : 20,
    width: widEl ? Number(widEl.value) : 10,
  });
  if (res && res.ok && res.pose_guide) {
    syncPoseGuideUi(res.pose_guide, true);
  }
}

async function randomizePoseGuide() {
  const res = await apiPost("/api/robot/pose_guide_randomize", {});
  if (res && res.ok && res.pose_guide) {
    syncPoseGuideUi(res.pose_guide, true);
  }
}

async function pollState({ force = false } = {}) {
  if (_pollInFlight && !force) return;
  _pollInFlight = true;
  const myPollSeq = ++_pollStateSeq;
  const histSeqBefore = _baseEvalHistSeq;
  const rlHistSeqBefore = _rlEvalHistSeq;
  try {
    const histSel = document.getElementById("base-eval-history-ckpt");
    const selectedHistCkpt = (histSel ? histSel.value : "").trim();
    const rlHistSel = document.getElementById("rl-eval-history-ckpt");
    const selectedRlHistCkpt = (rlHistSel ? rlHistSel.value : "").trim();
    const params = new URLSearchParams();
    if (selectedHistCkpt) params.set("base_eval_ckpt", selectedHistCkpt);
    if (selectedRlHistCkpt) params.set("rl_eval_ckpt", selectedRlHistCkpt);
    const qsStr = params.toString();
    const stateUrl = qsStr ? `/api/state?${qsStr}` : "/api/state";
    const resp = await fetch(stateUrl);
    if (!resp.ok) return;
    const data = await resp.json();
    if (myPollSeq < _lastAppliedPollSeq) return;
    _lastAppliedPollSeq = myPollSeq;
    const taskName = data.task_name || (data.config && data.config.task_name) || "piper_task";

    document.getElementById("role-badge").textContent = `role: ${data.role}`;
    if (data.role === "server") {
      document.getElementById("live-monitor").classList.add("hidden");
    }

    if (!_initializedDefaults) {
      _initializedDefaults = true;
      document.getElementById("hf-repo-id").value = data.default_hf_repo || "";
      document.getElementById("rl-learner-host").value = data.learner_host || "127.0.0.1";
      applyConfigFieldsToForm(data.config);
      if (data.robot && data.robot.base_eval && data.robot.base_eval.max_steps) {
        const beMaxEl = document.getElementById("base-eval-max-steps");
        if (beMaxEl) beMaxEl.value = data.robot.base_eval.max_steps;
      }
      if (data.robot && data.robot.rl_eval && data.robot.rl_eval.max_steps) {
        const reMaxEl = document.getElementById("rl-eval-max-steps");
        if (reMaxEl) reMaxEl.value = data.robot.rl_eval.max_steps;
      }
      if (data.robot && data.robot.cameras_config) {
        const mc = data.robot.cameras_config.main || {};
        const wc = data.robot.cameras_config.wrist || {};
        document.getElementById("cam-main-path").value = mc.index_or_path ?? "";
        document.getElementById("cam-main-exp").value = mc.exposure ?? 150;
        document.getElementById("cam-wrist-path").value = wc.index_or_path ?? "";
        document.getElementById("cam-wrist-exp").value = wc.exposure ?? 150;
      }
    }

    const r = data.robot;
    if (r) {
      const sb = document.getElementById("state-badge");
      sb.textContent = r.state + (r.mock ? " (MOCK)" : "");
      sb.className = "pill pill-state " + (
        r.state === "ESTOP" ? "danger" :
        r.state === "AWAITING_JUDGMENT" || r.state === "RESETTING" ? "warn" :
        r.state === "IDLE_READY" || r.state === "RL_RUNNING" || r.state === "BASE_EVAL_RUNNING" || r.state === "RL_EVAL_RUNNING" || r.state === "DEMO_RECORDING" ? "ok" : ""
      );
      document.getElementById("btn-clear-estop").classList.toggle("hidden", r.state !== "ESTOP");

      const wdCfg = (data.config && data.config.safety && data.config.safety.watchdog) || {};
      const maxCamAge = Number(wdCfg.max_camera_age_ms || 500);
      const maxCanAge = Number(wdCfg.max_can_age_ms || 500);
      const rb = r.health.robot || {};
      const rbHealthy =
        Boolean(rb.connected) &&
        !rb.estopped &&
        !(rb.driver_faults && rb.driver_faults.length > 0) &&
        (rb.can_age_ms == null || Number(rb.can_age_ms) <= maxCanAge);
      setWd("wd-robot", rbHealthy);
      const mCam = r.health.cameras && r.health.cameras.main;
      const wCam = r.health.cameras && r.health.cameras.wrist;
      setWd("wd-main-cam", mCam && mCam.connected && (mCam.frame_age_ms == null || Number(mCam.frame_age_ms) <= maxCamAge));
      setWd("wd-wrist-cam", wCam && wCam.connected && (wCam.frame_age_ms == null || Number(wCam.frame_age_ms) <= maxCamAge));
      setWd("wd-vr", r.health.teleop && r.health.teleop.connected);

      const eeEl = document.getElementById("ee-safety-line");
      if (eeEl) {
        const eeTxt = r.ee_pos ? `[${r.ee_pos.map((v) => v.toFixed(3)).join(", ")}]m` : "-";
        const wdObj = r.watchdog || { ok: true };
        const wdTxt = wdObj.ok ? "OK" : `ALERT (${wdObj.reason || "fault"})`;
        const wsTxt = r.workspace_violation ? ` | Clamp: ${r.workspace_violation}` : "";
        eeEl.textContent = `EE: ${eeTxt} | Watchdog: ${wdTxt}${wsTxt}`;
      }

      document.getElementById("main-cam-meta").textContent = mCam && mCam.frame_age_ms != null ? `${mCam.frame_age_ms}ms` : "-";
      document.getElementById("wrist-cam-meta").textContent = wCam && wCam.frame_age_ms != null ? `${wCam.frame_age_ms}ms` : "-";
      if (r.pose_guide) syncPoseGuideUi(r.pose_guide);
      document.getElementById("vr-clutch-badge").textContent =
        r.health.teleop && r.health.teleop.clutch_engaged ? "VR Clutch: ENGAGED" : "VR Clutch: OFF";

      const labels = ["J1", "J2", "J3", "J4", "J5", "J6", "Grip"];
      document.getElementById("joints-grid").innerHTML = (r.joints_deg || [])
        .map((v, i) => `<div class="joint-box"><span>${labels[i] || `D${i}`}</span><strong>${v.toFixed(1)}°</strong></div>`)
        .join("");

      let miniMode = r.rollout ? r.rollout.episode_mode : "-";
      let miniStep = r.rollout ? `${r.rollout.step} / ${r.rollout.max_steps}` : "0 / 0";
      if (r.state === "BASE_EVAL_RUNNING" && r.base_eval) {
        miniMode = "base_eval";
        miniStep = `${r.base_eval.step || 0} / ${r.base_eval.max_steps || 450}`;
      } else if (r.state === "RL_EVAL_RUNNING" && r.rl_eval) {
        miniMode = "rl_eval";
        miniStep = `${r.rl_eval.step || 0} / ${r.rl_eval.max_steps || 450}`;
      }
      document.getElementById("mini-mode").textContent = miniMode;
      document.getElementById("mini-step").textContent = miniStep;
      document.getElementById("mini-demos").textContent = r.demo ? r.demo.num_saved_episodes : 0;
      document.getElementById("mini-wseq").textContent = r.actor ? r.actor.weight_seq : 0;

      if (r.demo) {
        _syncPathSelect(
          "demo-dataset-select",
          r.demo.available_datasets || [],
          r.demo.dataset_dir_rel || r.demo.dataset_dir || `data/${taskName}`
        );
      }
      document.getElementById("demo-dir").textContent = r.demo ? r.demo.dataset_dir : "-";
      document.getElementById("demo-saved").textContent = r.demo ? r.demo.num_saved_episodes : 0;
      document.getElementById("demo-total-frames").textContent = r.demo && r.demo.total_frames != null ? r.demo.total_frames : 0;
      document.getElementById("demo-steps").textContent = r.demo ? r.demo.recording_step : 0;

      const epList = (r.demo && r.demo.episodes) || [];
      const epBox = document.getElementById("demo-episodes-box");
      if (epBox) {
        epBox.textContent = epList.length
          ? epList
              .slice()
              .reverse()
              .map((ep) => {
                const st = ep.steps != null ? `${ep.steps} steps` : "-";
                const dur = ep.duration_s != null ? ` (${ep.duration_s}s)` : "";
                return `#${String(ep.index).padStart(4, "0")} ${ep.filename} · ${st}${dur} · ${ep.size_mb.toFixed(2)} MB`;
              })
              .join("\n")
          : "저장된 에피소드가 없습니다.";
      }

      const demoLogs = (r.demo && r.demo.logs) || [];
      const logBox = document.getElementById("demo-logs-box");
      if (logBox) {
        const nextText = demoLogs.length ? demoLogs.join("\n") : "수집 로그 대기 중...";
        if (logBox.textContent !== nextText) {
          logBox.textContent = nextText;
          logBox.scrollTop = logBox.scrollHeight;
        }
      }

      const simTask = r.health && r.health.robot && r.health.robot.task;
      document.getElementById("sim-task-line").classList.toggle("hidden", !simTask);
      if (simTask) {
        document.getElementById("sim-stage").textContent = simTask.stage || "-";
        document.getElementById("sim-lid").textContent =
          `${simTask.lid_angle_deg != null ? simTask.lid_angle_deg : 0}°` +
          (simTask.lid_was_opened ? " (opened)" : "");
        document.getElementById("sim-cube").textContent = simTask.cube_in_box ? "YES" : "NO";
        document.getElementById("sim-success").textContent = simTask.task_success ? "PASS" : "-";
      }

      const isSimRobot = !r.mock && r.health && r.health.robot && r.health.robot.type === "sim_piper";
      document.getElementById("sim-batch-box").classList.toggle("hidden", !isSimRobot);
      if (isSimRobot && r.demo) {
        const rem = r.demo.sim_batch_remaining || 0;
        const tgt = r.demo.sim_batch_target || 0;
        document.getElementById("sim-batch-status").textContent =
          rem > 0 ? `진행 중: ${tgt - rem}/${tgt} 완료` : "";
      }

      if (r.last_error) setAlert(r.last_error, true);
    }

    const c = data.compute || {};
    const lr = c.learner || {};
    setWd("wd-learner", lr.connected);

    const hfState = (r && r.hf_status && r.hf_status.state !== "idle") ? r.hf_status : (c.hf_status || { state: "idle" });
    document.getElementById("hf-status-box").textContent =
      `HF 상태: ${hfState.state}` + (hfState.message ? ` | ${hfState.message}` : "") + (hfState.error ? ` | ERR: ${hfState.error}` : "");

    const fallbackDefaults = {
      config_path: data.config_path || `configs/${taskName}.yaml`,
      dataset_dir: `data/${taskName}`,
      e2c_dir: `checkpoints/${taskName}/e2c`,
      bc_save_dir: `checkpoints/${taskName}/base`,
      bc_ckpt: `checkpoints/${taskName}/base/bc_policy.pt`,
      work_dir: `outputs/${taskName}`,
    };

    const activeCfgPath = (c && c.config_path) || data.config_path || fallbackDefaults.config_path;
    const trainCfgBadge = document.getElementById("train-config-badge");
    if (trainCfgBadge) trainCfgBadge.textContent = `적용 중: ${activeCfgPath}`;
    const rlCfgBadge = document.getElementById("rl-config-badge");
    if (rlCfgBadge) rlCfgBadge.textContent = activeCfgPath;
    const rlWorkBadge = document.getElementById("rl-active-work-dir");
    if (rlWorkBadge) {
      const wStr = lr.work_dir || (c.artifacts && c.artifacts.defaults && c.artifacts.defaults.work_dir) || "-";
      rlWorkBadge.textContent = wStr;
    }

    if (c.artifacts) {
      const ds = c.artifacts.dataset || {};
      const avCfg = c.artifacts.available_configs || [];
      const avDs = c.artifacts.available_datasets || [];
      const avBcDirs = c.artifacts.available_bc_dirs || [];
      const avBc = c.artifacts.available_bc_ckpts || [];
      const avE2c = c.artifacts.available_e2c_dirs || [];
      const avWork = c.artifacts.available_work_dirs || [];
      _availableRuns = c.artifacts.available_runs || [];
      document.getElementById("server-artifacts-box").textContent =
        `Server 기본 데이터셋: ${ds.exists ? `${ds.num_episodes} eps (${ds.total_frames} frames)` : "없음"}\n` +
        `LaNE(decoupled): ${c.artifacts.e2c_decoupled_ready ? "Ready" : "-"} | ` +
        `LaNE(unified): ${c.artifacts.e2c_unified_ready ? "Ready" : "-"} | ` +
        `Diffusion BC: ${c.artifacts.bc_ready ? "Ready" : "-"} | ` +
        `best_actor: ${c.artifacts.best_actor_ready ? "Ready" : "-"}\n` +
        `탐지된 리소스: Dataset ${avDs.length}개 · BC ckpt ${avBc.length}개 · E2C ${avE2c.length}개 · Runs ${_availableRuns.length}개`;

      const def = Object.assign({}, fallbackDefaults, c.artifacts.defaults || {});
      _syncPathSelect("train-config-path", avCfg, def.config_path);
      _syncPathSelect("lane-dataset-dir", avDs, def.dataset_dir);
      _syncPathSelect("lane-save-dir", avE2c, def.e2c_dir);
      _syncPathSelect("bc-dataset-dir", avDs, def.dataset_dir);
      _syncPathSelect("bc-output-path", avBcDirs, def.bc_save_dir);
      _syncPathSelect("rl-dataset-dir", avDs, def.dataset_dir);
      _syncPathSelect("rl-bc-ckpt", avBc, def.bc_ckpt);
      _syncPathSelect("rl-e2c-dir", avE2c, def.e2c_dir);
      _syncRlResumeRunSelect(_availableRuns, avWork, def.work_dir);
      updateNewRunPreview();

      const localBeCkpts = (r && r.base_eval && r.base_eval.available_local_ckpts) || [];
      const mergedBeCkpts = Array.from(new Set([...(avBc || []), ...localBeCkpts])).sort();
      _syncPathSelect("base-eval-ckpt", mergedBeCkpts, def.bc_ckpt);

      const evalVidCkpts = (r && r.base_eval && r.base_eval.available_eval_video_ckpts) || [];
      const loadedCkptPath = (r && r.base_eval && r.base_eval.meta && r.base_eval.meta.ckpt_path) || "";
      const allHistCkpts = loadedCkptPath ? [...mergedBeCkpts, loadedCkptPath] : mergedBeCkpts;
      _syncBaseEvalHistorySelect(evalVidCkpts, allHistCkpts, loadedCkptPath);

      const avRlCkpts = c.artifacts.available_rl_ckpts || [];
      const localRlCkpts = (r && r.rl_eval && r.rl_eval.available_local_ckpts) || [];
      const rlVidCkpts = (r && r.rl_eval && r.rl_eval.available_eval_video_ckpts) || [];
      const loadedRlCkptPath = (r && r.rl_eval && r.rl_eval.meta && r.rl_eval.meta.rl_ckpt_path) || "";
      _syncRlEvalCkptSelect(avRlCkpts, localRlCkpts, def.rl_ckpt || "");
      _syncAutoOptionalSelect("rl-eval-bc-ckpt", mergedBeCkpts, "자동 (체크포인트 메타데이터 우선)");
      _syncAutoOptionalSelect("rl-eval-dataset-dir", avDs, "자동 (체크포인트 메타데이터 우선)");
      const allRlHistObjs = loadedRlCkptPath
        ? [..._availableRlCkpts, { path: loadedRlCkptPath }]
        : _availableRlCkpts;
      _syncRlEvalHistorySelect(rlVidCkpts, allRlHistObjs, loadedRlCkptPath);

      const laneSaveSel = document.getElementById("lane-save-dir");
      if (laneSaveSel && !laneSaveSel.dataset.pinnedValue && getSelectedPath("lane-dataset-dir")) {
        syncSavePathFromDataset("lane-dataset-dir", "lane-save-dir", "e2c");
      }
      const bcSaveSel = document.getElementById("bc-output-path");
      if (bcSaveSel && !bcSaveSel.dataset.pinnedValue && getSelectedPath("bc-dataset-dir")) {
        syncSavePathFromDataset("bc-dataset-dir", "bc-output-path", "base");
      }
    } else {
      document.getElementById("server-artifacts-box").textContent =
        "Server PC Web GUI 미연결 (--server-url 연결 시 Server 경로 목록 자동 표시)";
      _syncPathSelect("train-config-path", [], fallbackDefaults.config_path);
      _syncPathSelect("lane-dataset-dir", [], fallbackDefaults.dataset_dir);
      _syncPathSelect("lane-save-dir", [], fallbackDefaults.e2c_dir);
      _syncPathSelect("bc-dataset-dir", [], fallbackDefaults.dataset_dir);
      _syncPathSelect("bc-output-path", [], fallbackDefaults.bc_save_dir);
      _syncPathSelect("rl-dataset-dir", [], fallbackDefaults.dataset_dir);
      _syncPathSelect("rl-bc-ckpt", [], fallbackDefaults.bc_ckpt);
      _syncPathSelect("rl-e2c-dir", [], fallbackDefaults.e2c_dir);
      _availableRuns = [];
      _syncRlResumeRunSelect([], [], fallbackDefaults.work_dir);
      updateNewRunPreview();
      const localBeCkpts = (r && r.base_eval && r.base_eval.available_local_ckpts) || [];
      _syncPathSelect("base-eval-ckpt", localBeCkpts, fallbackDefaults.bc_ckpt);

      const evalVidCkpts = (r && r.base_eval && r.base_eval.available_eval_video_ckpts) || [];
      const loadedCkptPath = (r && r.base_eval && r.base_eval.meta && r.base_eval.meta.ckpt_path) || "";
      const allHistCkpts = loadedCkptPath ? [...localBeCkpts, loadedCkptPath] : localBeCkpts;
      _syncBaseEvalHistorySelect(evalVidCkpts, allHistCkpts, loadedCkptPath);

      const localRlCkpts = (r && r.rl_eval && r.rl_eval.available_local_ckpts) || [];
      const rlVidCkpts = (r && r.rl_eval && r.rl_eval.available_eval_video_ckpts) || [];
      const loadedRlCkptPath = (r && r.rl_eval && r.rl_eval.meta && r.rl_eval.meta.rl_ckpt_path) || "";
      _syncRlEvalCkptSelect([], localRlCkpts, localRlCkpts[0] ? localRlCkpts[0].path : "");
      _syncAutoOptionalSelect("rl-eval-bc-ckpt", localBeCkpts, "자동 (체크포인트 메타데이터 우선)");
      const localDs = (r && r.demo && r.demo.available_datasets) || [];
      _syncAutoOptionalSelect("rl-eval-dataset-dir", localDs, "자동 (체크포인트 메타데이터 우선)");
      const allRlHistObjs = loadedRlCkptPath
        ? [..._availableRlCkpts, { path: loadedRlCkptPath }]
        : _availableRlCkpts;
      _syncRlEvalHistorySelect(rlVidCkpts, allRlHistObjs, loadedRlCkptPath);
    }

    const syncedHistCkpt = (document.getElementById("base-eval-history-ckpt")?.value || "").trim();
    if (syncedHistCkpt && syncedHistCkpt !== selectedHistCkpt) {
      refreshBaseEvalHistory();
    }
    const syncedRlHistCkpt = (document.getElementById("rl-eval-history-ckpt")?.value || "").trim();
    if (syncedRlHistCkpt && syncedRlHistCkpt !== selectedRlHistCkpt) {
      refreshRlEvalHistory();
    }

    if (r && r.base_eval) {
      const be = r.base_eval;
      const metaEl = document.getElementById("base-eval-loaded-meta");
      if (metaEl) {
        if (be.loaded && be.meta) {
          metaEl.textContent =
            `로드 완료: ${be.meta.ckpt_path} | DDIM=${be.meta.ddim_steps} · n_obs=${be.meta.n_obs_steps} · ` +
            `n_act=${be.meta.n_action_steps} · device=${be.meta.device}${be.meta.fp16 ? " (FP16)" : ""}` +
            (be.meta.downloaded ? " · [Server에서 다운로드됨]" : " · [로컬]");
        } else {
          metaEl.textContent = "로드된 Base Policy 없음";
        }
      }
      const beStepEl = document.getElementById("base-eval-step");
      if (beStepEl) beStepEl.textContent = `${be.step || 0} / ${be.max_steps || 450}`;
      const beLatEl = document.getElementById("base-eval-latency");
      if (beLatEl) {
        const avgS = be.avg_infer_ms != null ? be.avg_infer_ms.toFixed(1) : "-";
        const chkS = be.avg_chunk_ms != null ? be.avg_chunk_ms.toFixed(1) : "-";
        beLatEl.textContent = `${avgS} / ${chkS} ms`;
      }
      if (histSeqBefore === _baseEvalHistSeq && syncedHistCkpt === selectedHistCkpt) {
        renderBaseEvalHistory(be);
      }
    }

    if (r && r.rl_eval) {
      const re = r.rl_eval;
      const metaEl = document.getElementById("rl-eval-loaded-meta");
      if (metaEl) {
        if (re.loaded && re.meta) {
          const dlTags = [];
          if (re.meta.rl_downloaded) dlTags.push("RL다운로드");
          if (re.meta.bc_downloaded) dlTags.push("BC다운로드");
          const stepInfo = re.meta.online_steps != null ? ` · online=${Number(re.meta.online_steps).toLocaleString()}` : "";
          const srInfo = re.meta.best_ma_sr != null ? ` · best=${Math.round(Number(re.meta.best_ma_sr) * 100)}%` : "";
          metaEl.textContent =
            `로드 완료: ${re.meta.rl_ckpt_path}\n` +
            `Base: ${re.meta.bc_ckpt_path} | DDIM=${re.meta.ddim_steps} · scale=${re.meta.action_scale}` +
            `${stepInfo}${srInfo} · device=${re.meta.device}${re.meta.fp16 ? " (FP16)" : ""}` +
            (dlTags.length ? ` · [${dlTags.join("+")}]` : " · [로컬]");
        } else {
          metaEl.textContent = "로드된 RL Policy 없음";
        }
      }
      const reStepEl = document.getElementById("rl-eval-step");
      if (reStepEl) reStepEl.textContent = `${re.step || 0} / ${re.max_steps || 450}`;
      const reLatEl = document.getElementById("rl-eval-latency");
      if (reLatEl) {
        const avgT = re.avg_infer_ms != null ? re.avg_infer_ms.toFixed(1) : "-";
        const avgR = re.avg_res_ms != null ? re.avg_res_ms.toFixed(1) : "-";
        const chkS = re.avg_chunk_ms != null ? re.avg_chunk_ms.toFixed(1) : "-";
        reLatEl.textContent = `${avgT} / ${avgR} / ${chkS} ms`;
      }
      if (rlHistSeqBefore === _rlEvalHistSeq && syncedRlHistCkpt === selectedRlHistCkpt) {
        renderRlEvalHistory(re);
      }
    }

    const job = c.active_job || c.last_job;
    if (job) {
      document.getElementById("job-progress-text").textContent =
        `${job.type} (${job.status}) ${job.current}/${job.total}` + (job.last_metric != null ? ` metric=${job.last_metric.toFixed(5)}` : "");
      document.getElementById("job-progress-bar").style.width = `${Math.round((job.progress || 0) * 100)}%`;
      const jobLogsEl = document.getElementById("job-logs");
      if (jobLogsEl) {
        const nextJobText = (job.logs || []).slice(-120).join("\n");
        if (jobLogsEl.textContent !== nextJobText) {
          const hadContent = jobLogsEl.textContent.length > 0;
          const nearBottom = jobLogsEl.scrollHeight - jobLogsEl.scrollTop - jobLogsEl.clientHeight <= 40;
          jobLogsEl.textContent = nextJobText;
          if (!hadContent || nearBottom) {
            jobLogsEl.scrollTop = jobLogsEl.scrollHeight;
          }
        }
      }
    }

    const maWinEl = document.getElementById("rl-ma-window");
    const maWindow = Number(lr.moving_avg_window || (maWinEl ? maWinEl.value : 50) || 50);
    const maWLabelEl = document.getElementById("kpi-ma-w-label");
    if (maWLabelEl) maWLabelEl.textContent = `이동평균 성공률 (MA-${maWindow})`;
    document.getElementById("kpi-ma-w").textContent = `${Math.round((lr.moving_avg_sr || 0) * 100)}%`;

    let refBaselineSr = null;
    const ckptBaseEval = _resolveCheckpointBaseEval(lr, r);
    const baseSrLabelEl = document.getElementById("kpi-base-sr-label");
    const baseSrEl = document.getElementById("kpi-base-sr");
    if (ckptBaseEval) {
      refBaselineSr = Number(ckptBaseEval.success_rate || 0);
      if (baseSrLabelEl) baseSrLabelEl.textContent = `Base Policy 기준 (${ckptBaseEval.ckpt_dir_name})`;
      if (baseSrEl) {
        baseSrEl.textContent = `${Math.round(refBaselineSr * 100)}% (${ckptBaseEval.num_successes}/${ckptBaseEval.num_episodes})`;
        baseSrEl.title = `저장된 Base Policy Eval 기록: ${ckptBaseEval.history_dir || ""}`;
      }
    } else if (lr.connected && ((lr.base_eval_episodes || 0) > 0 || (lr.baseline_sr || 0) > 0)) {
      refBaselineSr = Number(lr.baseline_sr || 0);
      if (baseSrLabelEl) baseSrLabelEl.textContent = "Base Policy 기준 성공률";
      if (baseSrEl) {
        baseSrEl.textContent = `${Math.round(refBaselineSr * 100)}%`;
        baseSrEl.title = "";
      }
    } else {
      if (baseSrLabelEl) baseSrLabelEl.textContent = "Base Policy 기준 성공률";
      if (baseSrEl) {
        baseSrEl.textContent = "-";
        baseSrEl.title = "Base Policy Eval 탭에서 체크포인트를 평가하면 자동 표시됩니다.";
      }
    }
    const evalSrLabelEl = document.getElementById("kpi-eval-sr-label");
    const evalSrEl = document.getElementById("kpi-eval-sr");
    const evalEps = Number(lr.eval_episodes || 0);
    const evalSucc = Number(lr.eval_successes || 0);
    const evalRounds = Array.isArray(lr.eval_rounds) ? lr.eval_rounds : [];
    const latestRound = lr.latest_eval_round || (evalRounds.length > 0 ? evalRounds[evalRounds.length - 1] : null);
    if (evalEps > 0) {
      if (latestRound) {
        if (evalSrLabelEl) {
          evalSrLabelEl.textContent = evalRounds.length > 1 ? `최근 RL Eval (R${latestRound.round_index})` : "RL Eval 성공률";
        }
        if (evalSrEl) {
          evalSrEl.textContent =
            `${Math.round((latestRound.success_rate || 0) * 100)}% (${latestRound.num_successes}/${latestRound.num_episodes})`;
          evalSrEl.title =
            `누적 RL Eval: ${Math.round((lr.eval_sr || 0) * 100)}% (${evalSucc}/${evalEps}) · 총 ${evalRounds.length}라운드`;
        }
      } else {
        if (evalSrLabelEl) evalSrLabelEl.textContent = "RL Eval 성공률";
        if (evalSrEl) {
          evalSrEl.textContent = `${Math.round((lr.eval_sr || 0) * 100)}% (${evalSucc}/${evalEps})`;
          evalSrEl.title = "";
        }
      }
    } else {
      if (evalSrLabelEl) evalSrLabelEl.textContent = "Eval 성공률";
      if (evalSrEl) {
        evalSrEl.textContent = "-";
        evalSrEl.title = "RL Eval 시작 버튼으로 무노이즈 평가를 실행하면 표시됩니다.";
      }
    }
    document.getElementById("kpi-best-sr").textContent = `${Math.round((lr.best_ma_sr || 0) * 100)}%`;
    document.getElementById("kpi-steps").textContent = `${lr.online_steps || 0} / ${lr.grad_steps || 0}`;
    const lm = lr.latest_metrics || {};
    document.getElementById("kpi-losses").textContent =
      `${lm["train/critic_loss"] != null ? lm["train/critic_loss"].toFixed(3) : "-"} / ` +
      `${lm["train/actor_loss_total"] != null ? lm["train/actor_loss_total"].toFixed(3) : "-"}`;
    const ls = lr.learning_starts || 1;
    const wp = lr.warmup_done ? 100 : Math.min(99, Math.round(((lr.online_steps || 0) / ls) * 100));
    const epsStr = lr.progressive_exploration_enable
      ? ` · ε=${Number(lr.progressive_epsilon != null ? lr.progressive_epsilon : 0).toFixed(2)}`
      : "";
    document.getElementById("kpi-warmup").textContent = lr.warmup_done
      ? `DONE${epsStr}`
      : `${wp}% (${lr.warmup_mode || "-"}${epsStr})`;

    const RL_LEARNER_STATE_LABELS = {
      warmup_collect: "Warmup 수집 중 (Grad 정지)",
      critic_warmup: "Critic Warmup 실행 중",
      training: "비동기 학습 중",
      idle_utd_cap: "UTD 상한 도달 · 새 에피소드 대기",
      paused_during_ep: "에피소드 중 업데이트 일시정지",
    };
    const RL_PHASE_CLASSES = [
      "phase-idle",
      "phase-init",
      "phase-warmup",
      "phase-critic",
      "phase-rl-ramp",
      "phase-rl-full",
    ];

    function updateRlPhaseBanner(lr, r) {
      const bannerEl = document.getElementById("rl-phase-banner");
      const titleEl = document.getElementById("rl-phase-title");
      const detailEl = document.getElementById("rl-phase-detail");
      if (!bannerEl || !titleEl || !detailEl) return;

      const connected = Boolean(lr && lr.connected);
      const processRunning = Boolean(lr && lr.process_running);
      const actorConnected = Boolean(r && r.actor && r.actor.connected);
      const robotState = r && r.state ? String(r.state) : "";
      const epMode = r && r.rollout && r.rollout.episode_mode ? String(r.rollout.episode_mode) : "";
      const actorSuffix = actorConnected
        ? (epMode && robotState && robotState !== "IDLE_READY"
            ? (epMode === "eval"
                ? "Actor Eval 실행 (무노이즈 · 버퍼 미반영)"
                : `Actor 실행 (${epMode})`)
            : "Actor 연결됨")
        : "Actor 미연결";

      let phaseClass = "phase-idle";
      let title = "미연결 · Learner 대기";
      let detail = actorConnected
        ? `${actorSuffix} · Learner 응답 대기`
        : "Learner를 시작하고 Actor를 연결하세요";

      if (!connected) {
        if (processRunning) {
          phaseClass = "phase-init";
          title = "Learner 초기화 중";
          detail = `Offline Buffer / DINOv2 로딩 중 · ${actorSuffix}`;
        }
      } else {
        const lState = lr.learner_state || "";
        const onlineSteps = Number(lr.online_steps || 0);
        const learningStarts = Math.max(0, Number(lr.learning_starts || 0));
        const warmupDone = Boolean(lr.warmup_done);
        const isEeIk = lr.action_noise_space === "ee_ik";

        if (lState === "warmup_collect" || (!warmupDone && lState !== "critic_warmup" && onlineSteps < learningStarts)) {
          const pct = learningStarts > 0 ? Math.min(100, Math.round((onlineSteps / learningStarts) * 100)) : 0;
          phaseClass = "phase-warmup";
          title = "Phase 1 · Online Buffer Warmup";
          detail = `${onlineSteps}/${learningStarts} steps (${pct}%) · mode=${lr.warmup_mode || "noisy_base"}${isEeIk ? " · EE-IK" : ""} · ${actorSuffix}`;
        } else if (lState === "critic_warmup" || !warmupDone) {
          const prog = Number(lr.critic_warmup_progress || 0);
          const total = Math.max(0, Number(lr.critic_warmup_steps || 0));
          const pct = total > 0 ? Math.min(100, Math.round((prog / total) * 100)) : 0;
          phaseClass = "phase-critic";
          title = "Phase 2 · Critic Warmup";
          detail = `${prog}/${total} steps (${pct}%) · Actor 동결 · ${actorSuffix}`;
        } else {
          const actorUpdates = Number(lr.actor_updates || 0);
          const actorLrWarmupSteps = Math.max(0, Number(lr.actor_lr_warmup_steps || 0));
          const progEnable = Boolean(lr.progressive_exploration_enable);
          const progEps = lr.progressive_epsilon != null ? Number(lr.progressive_epsilon) : 1.0;
          const lrRamping = actorLrWarmupSteps > 0 && actorUpdates < actorLrWarmupSteps;
          const epsRamping = progEnable && progEps < 1.0;
          const stateText = RL_LEARNER_STATE_LABELS[lState] || lState || "연결됨";

          if (lrRamping || epsRamping) {
            const lrPct = actorLrWarmupSteps > 0 ? Math.min(100, Math.round((actorUpdates / actorLrWarmupSteps) * 100)) : 100;
            phaseClass = "phase-rl-ramp";
            title = "Phase 3 · Residual RL (점진 개방)";
            const parts = [];
            if (actorLrWarmupSteps > 0) parts.push(`Actor LR ${lrPct}%`);
            if (progEnable) parts.push(`ε=${progEps.toFixed(2)}`);
            if (isEeIk) parts.push("EE-IK");
            parts.push(stateText);
            parts.push(actorSuffix);
            detail = parts.join(" · ");
          } else {
            phaseClass = "phase-rl-full";
            title = "Phase 4 · Residual RL (Full)";
            const parts = [`grad ${Number(lr.grad_steps || 0)}`, "Actor LR 100%"];
            if (progEnable) parts.push(`ε=${progEps.toFixed(2)}`);
            if (isEeIk) parts.push("EE-IK");
            parts.push(stateText);
            parts.push(actorSuffix);
            detail = parts.join(" · ");
          }
        }
      }

      bannerEl.classList.remove(...RL_PHASE_CLASSES);
      bannerEl.classList.add(phaseClass);
      titleEl.textContent = title;
      detailEl.textContent = detail;
    }

    function _evalStddevSchedule(schdl, step, fallback) {
      if (schdl == null) return Number(fallback || 0);
      const asNum = Number(schdl);
      if (Number.isFinite(asNum)) return asNum;
      const m = String(schdl).match(/^linear\((.+),(.+),(.+)\)$/);
      if (m) {
        const init = Number(m[1]);
        const fin = Number(m[2]);
        const dur = Math.max(1.0, Number(m[3]));
        const mix = Math.min(1.0, Math.max(0.0, Number(step || 0) / dur));
        if (Number.isFinite(init) && Number.isFinite(fin)) {
          return (1.0 - mix) * init + mix * fin;
        }
      }
      return Number(fallback || 0);
    }

    function _formatNoiseSpaceText(noiseSpace, includeRot, maskGrip) {
      const gripNote = maskGrip ? " · Gripper 제외" : "";
      if (noiseSpace === "ee_ik") {
        return `${includeRot ? "6D EE-IK (위치+회전 → IK)" : "3D EE-IK (위치만 → IK)"}${gripNote}`;
      }
      return `Joint Space (정규화 ${maskGrip ? "J1–J6 · Gripper 제외" : "J1–J7"})`;
    }

    function updateRlNoiseAndPolicyDecoratorBox(lr, r) {
      const badgeEl = document.getElementById("rl-noise-mode-badge");
      const spaceEl = document.getElementById("rl-live-noise-space");
      const levelEl = document.getElementById("rl-live-noise-level");
      const pdPillEl = document.getElementById("rl-pd-active-pill");
      const pdDetailEl = document.getElementById("rl-live-pd-detail");
      if (!badgeEl || !spaceEl || !levelEl || !pdPillEl || !pdDetailEl) return;

      const connected = Boolean(lr && lr.connected);
      const actorConn = Boolean(r && r.actor && r.actor.connected);
      const actorStatus = r && r.actor ? r.actor.runtime_status : null;
      const robotState = r && r.state ? String(r.state) : "";
      const isActiveEp = robotState === "RL_RUNNING" || robotState === "AWAITING_JUDGMENT";

      const setPill = (el, baseCls, variantCls, text) => {
        el.className = `${baseCls} ${variantCls}`;
        el.textContent = text;
      };

      if (!connected && !actorConn) {
        setPill(badgeEl, "rl-status-pill", "pill-idle", "미연결");
        spaceEl.textContent = "-";
        levelEl.textContent = "-";
        setPill(pdPillEl, "rl-pd-pill", "pd-idle", "대기");
        pdDetailEl.textContent = "Learner를 시작하고 Actor를 연결하면 실시간 노이즈 · Policy Decorator 상태가 표시됩니다.";
        return;
      }

      if (isActiveEp && actorStatus && actorStatus.active_episode) {
        const epMode = String(actorStatus.episode_mode || "rl");
        const nSpace = String(actorStatus.noise_space || "ee_ik");
        const incRot = Boolean(actorStatus.ee_noise_include_rotation);
        const maskGrip = actorStatus.mask_gripper_residual != null ? Boolean(actorStatus.mask_gripper_residual) : true;
        const cfgSpaceLabel = _formatNoiseSpaceText(nSpace, incRot, maskGrip);
        const modeLabels = {
          rl: "RL Train",
          warmup_noisy: "Warmup (Noisy Base)",
          warmup_pure: "Warmup (Pure Base)",
          eval: "RL Eval",
          base_eval: "Base-Only Eval",
        };
        const modeLabel = modeLabels[epMode] || epMode;
        if (robotState === "RL_RUNNING") {
          setPill(badgeEl, "rl-status-pill", "pill-run", `실행 중 · ${modeLabel}`);
        } else {
          setPill(badgeEl, "rl-status-pill", "pill-wait", `판정 대기 · ${modeLabel}`);
        }

        const nActive = Boolean(actorStatus.noise_active);
        const nDist = String(actorStatus.noise_distribution || "none");
        const nScale = Number(actorStatus.noise_scale || 0);
        const posMm = Number(actorStatus.ee_pos_mm || 0);
        const rotDeg = Number(actorStatus.ee_rot_deg || 0);
        const clipSig = Number(actorStatus.ee_noise_clip_sigma != null ? actorStatus.ee_noise_clip_sigma : 3.0);

        if (!nActive) {
          spaceEl.textContent = `적용 안 함 (무노이즈 · 설정: ${cfgSpaceLabel})`;
          let reason = "탐색 노이즈 OFF";
          if (actorStatus.policy_decorator_state === "ep_pure_base") reason = "PD Pure Base 에피소드";
          else if (epMode === "eval") reason = "Eval 무노이즈";
          else if (epMode === "warmup_pure") reason = "Warmup Pure Base";
          else if (epMode === "base_eval") reason = "Base-Only Eval";
          else if (nScale <= 0) reason = "scale=0";
          levelEl.textContent = `없음 (0.0 · ${reason})`;
        } else {
          spaceEl.textContent = cfgSpaceLabel;
          if (nDist === "uniform") {
            levelEl.textContent =
              nSpace === "ee_ik"
                ? `Uniform (scale=${nScale.toFixed(2)}) → 위치 ±${posMm.toFixed(1)} mm${incRot ? ` / 회전 ±${rotDeg.toFixed(2)}°` : " (회전 OFF)"}`
                : `Uniform → ±${nScale.toFixed(3)} (정규화 [-1, 1])`;
          } else {
            levelEl.textContent =
              nSpace === "ee_ik"
                ? `Truncated Normal (±${clipSig.toFixed(1)}σ, std=${nScale.toFixed(3)}) → 위치 σ=${posMm.toFixed(2)} mm (±${(posMm * clipSig).toFixed(1)} mm)${incRot ? ` / 회전 σ=${rotDeg.toFixed(2)}° (±${(rotDeg * clipSig).toFixed(1)}°)` : " (회전 OFF)"}`
                : `Truncated Normal (±${clipSig.toFixed(1)}σ) → σ=${nScale.toFixed(3)} (정규화 [-1, 1])`;
          }
        }

        const pdState = String(actorStatus.policy_decorator_state || "");
        const actScale = Number(actorStatus.action_scale != null ? actorStatus.action_scale : 0.03).toFixed(2);
        const pdEps = Number(actorStatus.policy_decorator_epsilon != null ? actorStatus.policy_decorator_epsilon : 1.0);
        const pdPct = Math.round(pdEps * 100);
        if (pdState === "ep_active") {
          setPill(pdPillEl, "rl-pd-pill", "pd-on", "RESIDUAL ON");
          pdDetailEl.textContent = `이번 에피소드 Residual 활성 (scale=${actScale}) · Policy Decorator ON (ε=${pdEps.toFixed(2)} / ${pdPct}%, episode 단위)`;
        } else if (pdState === "ep_pure_base") {
          setPill(pdPillEl, "rl-pd-pill", "pd-base", "PURE BASE (RES OFF)");
          pdDetailEl.textContent = `이번 에피소드 Pure Base 선택됨 (Residual 0 · 노이즈 0) · Policy Decorator ON (ε=${pdEps.toFixed(2)} / ${pdPct}%, episode 단위)`;
        } else if (pdState === "step_stochastic") {
          const stepResOn = Boolean(actorStatus.last_step_use_residual);
          const resCnt = Number(actorStatus.step_res_active_count || 0);
          const totCnt = Number(actorStatus.step_total_count || 0);
          setPill(
            pdPillEl,
            "rl-pd-pill",
            stepResOn ? "pd-on" : "pd-base",
            stepResOn ? "RESIDUAL ON (STEP)" : "PURE BASE (STEP)"
          );
          pdDetailEl.textContent = `스텝별 확률 적용 (ε=${pdEps.toFixed(2)} / ${pdPct}%, step 단위) · 활성 스텝 ${resCnt}/${totCnt}`;
        } else if (pdState === "disabled_always_on") {
          setPill(pdPillEl, "rl-pd-pill", "pd-on", "RESIDUAL ON");
          pdDetailEl.textContent = `Policy Decorator OFF · Residual 항상 활성 (scale=${actScale})`;
        } else if (pdState === "eval_always_on") {
          setPill(pdPillEl, "rl-pd-pill", "pd-on", "EVAL · RESIDUAL ON");
          pdDetailEl.textContent = `Eval 모드 · Residual 항상 활성 (scale=${actScale} · 탐색 노이즈 0)`;
        } else if (pdState === "warmup_noisy") {
          setPill(pdPillEl, "rl-pd-pill", "pd-warmup", "WARMUP (RES OFF)");
          pdDetailEl.textContent = "Phase 1 Warmup · Residual 미적용 (Base + Warmup 노이즈만 수행)";
        } else if (pdState === "warmup_pure") {
          setPill(pdPillEl, "rl-pd-pill", "pd-base", "PURE BASE (RES OFF)");
          pdDetailEl.textContent = "Phase 1 Pure Base Warmup · Residual 0 · 노이즈 0";
        } else if (pdState === "bypass_base_eval") {
          setPill(pdPillEl, "rl-pd-pill", "pd-base", "BASE ONLY (RES OFF)");
          pdDetailEl.textContent = "Base-Only Eval · Residual 0 · 노이즈 0";
        } else {
          setPill(pdPillEl, "rl-pd-pill", "pd-idle", pdState || "대기");
          pdDetailEl.textContent = `에피소드 상태: ${epMode}`;
        }
        return;
      }

      // Case 2: Idle preview — prefer connected Learner metadata so live parameter updates reflect at once
      const src = connected ? lr : actorStatus || {};
      const nSpace = String(src.action_noise_space || src.noise_space || "ee_ik");
      const incRot = src.ee_noise_include_rotation != null ? Boolean(src.ee_noise_include_rotation) : true;
      const maskGrip = src.mask_gripper_residual != null ? Boolean(src.mask_gripper_residual) : true;
      const posScaleM = Number(src.ee_pos_scale_m != null ? src.ee_pos_scale_m : 0.05);
      const rotScaleDeg = Number(src.ee_rot_scale_deg != null ? src.ee_rot_scale_deg : 28.6479);
      const clipSig = Number(src.ee_noise_clip_sigma != null ? src.ee_noise_clip_sigma : 3.0);
      const onlineSteps = Number(src.online_steps != null ? src.online_steps : (actorStatus ? actorStatus.learner_online_steps : 0));
      const onlineEps = Number(src.online_episodes != null ? src.online_episodes : 0);
      const warmupDone = Boolean(src.warmup_done);
      const warmupMode = String(src.warmup_mode || "noisy_base");
      const pureBaseEps = Number(src.warmup_pure_base_episodes != null ? src.warmup_pure_base_episodes : 3);
      const pdEnable = Boolean(src.progressive_exploration_enable ?? src.policy_decorator_enable);
      const pdGran = String(src.progressive_exploration_granularity || src.policy_decorator_granularity || "episode");
      const pdStart = Number(src.progressive_exploration_start_steps ?? src.policy_decorator_start_steps ?? 3000);
      const pdEnd = Number(src.progressive_exploration_end_steps ?? src.policy_decorator_end_steps ?? 20000);
      let pdEps = 1.0;
      if (pdEnable) {
        if (src.progressive_epsilon != null) pdEps = Number(src.progressive_epsilon);
        else if (src.policy_decorator_epsilon != null) pdEps = Number(src.policy_decorator_epsilon);
        else if (pdEnd <= pdStart || onlineSteps >= pdEnd) pdEps = onlineSteps <= pdStart ? 0.0 : 1.0;
        else pdEps = Math.max(0.0, Math.min(1.0, (onlineSteps - pdStart) / (pdEnd - pdStart)));
      }
      const actScale = Number(
        src.action_scale != null
          ? src.action_scale
          : (actorStatus && actorStatus.action_scale != null ? actorStatus.action_scale : 0.03)
      ).toFixed(2);
      const cfgSpaceLabel = _formatNoiseSpaceText(nSpace, incRot, maskGrip);

      const lastEpNote =
        actorStatus && actorStatus.last_finished_ep_mode
          ? ` · 직전(${actorStatus.last_finished_ep_mode}): ${actorStatus.last_finished_ep_use_residual ? "Residual ON" : "Pure Base"}`
          : "";

      setPill(badgeEl, "rl-status-pill", "pill-idle", "대기 중 · 다음 Train 미리보기");

      if (!warmupDone) {
        const isCriticWarmup = connected && (lr.learner_state === "critic_warmup" || onlineSteps >= Number(lr.learning_starts || 0));
        const isPure = warmupMode === "pure_base" || (warmupMode === "hybrid" && onlineEps < pureBaseEps);
        const wScale = Number(src.random_action_noise_scale != null ? src.random_action_noise_scale : 0.2);
        if (isPure || wScale <= 0) {
          spaceEl.textContent = `적용 안 함 (무노이즈 · 설정: ${cfgSpaceLabel})`;
          levelEl.textContent = isPure ? "없음 (0.0 · Warmup Pure Base)" : "없음 (0.0 · scale=0)";
          setPill(pdPillEl, "rl-pd-pill", "pd-base", "WARMUP (PURE BASE)");
          pdDetailEl.textContent = `Phase 1 Warmup (${warmupMode}) · Residual 미적용${lastEpNote}`;
        } else {
          const wPosMm = wScale * posScaleM * 1000.0;
          const wRotDeg = incRot ? wScale * rotScaleDeg : 0.0;
          spaceEl.textContent = cfgSpaceLabel;
          levelEl.textContent =
            nSpace === "ee_ik"
              ? `Uniform (scale=${wScale.toFixed(2)}) → 위치 ±${wPosMm.toFixed(1)} mm${incRot ? ` / 회전 ±${wRotDeg.toFixed(2)}°` : " (회전 OFF)"}`
              : `Uniform → ±${wScale.toFixed(3)} (정규화 [-1, 1])`;
          setPill(pdPillEl, "rl-pd-pill", "pd-warmup", isCriticWarmup ? "CRITIC WARMUP 대기" : "WARMUP (RES OFF)");
          pdDetailEl.textContent = isCriticWarmup
            ? `Critic Warmup 진행 중 (완료 후 RL 전환 · 그전엔 ${warmupMode} 적용)${lastEpNote}`
            : `Phase 1 Warmup (${warmupMode}) · Residual 미적용 · Base + Warmup 노이즈 대기${lastEpNote}`;
        }
        return;
      }

      const stdVal = _evalStddevSchedule(src.stddev_schedule, onlineSteps, src.stddev_max != null ? src.stddev_max : 0.05);
      const posMm = stdVal * posScaleM * 1000.0;
      const rotDeg = incRot ? stdVal * rotScaleDeg : 0.0;
      const pdPct = Math.round(pdEps * 100);

      if (pdEnable && pdEps <= 0) {
        spaceEl.textContent = `적용 안 함 (무노이즈 · 설정: ${cfgSpaceLabel})`;
        levelEl.textContent = `없음 (0.0 · PD ε=0.00 대기, 설정 std=${stdVal.toFixed(3)})`;
      } else if (stdVal <= 0) {
        spaceEl.textContent = `적용 안 함 (무노이즈 · 설정: ${cfgSpaceLabel})`;
        levelEl.textContent = "없음 (0.0 · stddev=0)";
      } else {
        spaceEl.textContent = cfgSpaceLabel;
        levelEl.textContent =
          nSpace === "ee_ik"
            ? `Truncated Normal (±${clipSig.toFixed(1)}σ, std=${stdVal.toFixed(3)}) → 위치 σ=${posMm.toFixed(2)} mm (±${(posMm * clipSig).toFixed(1)} mm)${incRot ? ` / 회전 σ=${rotDeg.toFixed(2)}° (±${(rotDeg * clipSig).toFixed(1)}°)` : " (회전 OFF)"}`
            : `Truncated Normal (±${clipSig.toFixed(1)}σ) → σ=${stdVal.toFixed(3)} (정규화 [-1, 1])`;
      }

      if (!pdEnable) {
        setPill(pdPillEl, "rl-pd-pill", "pd-on", "RESIDUAL ON (예정)");
        pdDetailEl.textContent = `Policy Decorator OFF · 다음 Train 시 Residual 항상 활성 (scale=${actScale})${lastEpNote}`;
      } else if (pdEps <= 0) {
        setPill(pdPillEl, "rl-pd-pill", "pd-base", "PD 대기 (ε=0%)");
        pdDetailEl.textContent = `Policy Decorator ON (${pdGran} 단위 · ${pdStart}→${pdEnd} steps) · 현재 Pure Base 확률 100%${lastEpNote}`;
      } else if (pdEps >= 1.0) {
        setPill(pdPillEl, "rl-pd-pill", "pd-on", "PD 활성 100% (ε=1.00)");
        pdDetailEl.textContent = `Policy Decorator ON (${pdGran} 단위 · ${pdStart}→${pdEnd} steps 완료) · Residual 항상 활성 (scale=${actScale})${lastEpNote}`;
      } else {
        setPill(pdPillEl, "rl-pd-pill", "pd-on", `PD 확률 활성 (ε=${pdPct}%)`);
        pdDetailEl.textContent = `Policy Decorator ON (${pdGran} 단위 · ${pdStart}→${pdEnd} steps) · 다음 Train 에피소드 Residual 확률 ${pdPct}% (scale=${actScale})${lastEpNote}`;
      }
    }

    const stateLabels = RL_LEARNER_STATE_LABELS;
    const lrBadgeEl = document.getElementById("rl-learner-state-badge");
    const utdBarEl = document.getElementById("rl-utd-bar");
    const utdTextEl = document.getElementById("rl-utd-text");
    const syncTextEl = document.getElementById("rl-weight-sync-text");
    const gradSteps = Number(lr.grad_steps || 0);
    const maxAllowed = Number(
      lr.max_allowed_grads != null
        ? lr.max_allowed_grads
        : Math.floor(Number(lr.online_steps || 0) * Number(lr.target_utd || 0))
    );
    const utdPct = maxAllowed > 0 ? Math.min(100, Math.round((gradSteps / maxAllowed) * 100)) : 0;
    if (lrBadgeEl) {
      lrBadgeEl.textContent = lr.connected
        ? (stateLabels[lr.learner_state] || lr.learner_state || "연결됨")
        : "Learner 미연결";
    }
    updateRlPhaseBanner(lr, r);
    if (utdBarEl) utdBarEl.style.width = `${utdPct}%`;
    if (utdTextEl) {
      const pubInt = lr.weight_publish_interval || 50;
      utdTextEl.textContent =
        `UTD 예산: ${gradSteps.toLocaleString()} / ${maxAllowed.toLocaleString()} grad steps (${utdPct}%)` +
        ` · publish 주기: ${pubInt} step`;
    }
    if (syncTextEl) {
      const actorConn = Boolean(r && r.actor && r.actor.connected);
      const actorSeq = actorConn ? Number(r.actor.weight_seq || 0) : null;
      const pendingSeq = actorConn && r.actor.pending_weight_seq != null ? Number(r.actor.pending_weight_seq) : null;
      const learnerSeq = lr.connected && lr.weight_seq != null ? Number(lr.weight_seq) : null;
      const actorStr = actorSeq != null ? `#${actorSeq}` : "-";
      const learnerStr = learnerSeq != null ? `#${learnerSeq}` : "-";
      let bufStr = "비어있음";
      if (pendingSeq != null) {
        bufStr = actorSeq != null && pendingSeq > actorSeq ? `#${pendingSeq} (스왑 대기)` : `#${pendingSeq}`;
      }
      let syncNote = "";
      if (actorConn && lr.connected && actorSeq != null && learnerSeq != null) {
        const behind = learnerSeq > actorSeq || (pendingSeq != null && pendingSeq > actorSeq);
        syncNote = behind ? " · ⏳ 경계 스왑 예정" : " · ✓ 최신 동기화됨";
      }
      syncTextEl.textContent = `Actor 적용: ${actorStr} | 1-슬롯 버퍼: ${bufStr} | Learner 발행: ${learnerStr}${syncNote}`;
    }
    updateRlNoiseAndPolicyDecoratorBox(lr, r);

    const hist = lr.episode_history || [];
    drawSuccessChart(hist, refBaselineSr, Number(lr.online_steps || 0), evalRounds);
    document.getElementById("ep-history-body").innerHTML = hist
      .slice(-20)
      .reverse()
      .map(
        (ep) =>
          `<tr class="${ep.mode === "eval" ? "ep-row-eval" : ""}"><td>${ep.ep_index}</td><td>${ep.mode === "eval" ? "EVAL" : ep.mode}</td><td>${ep.outcome}</td><td>${ep.steps}</td>` +
          `<td>${Math.round((ep.moving_avg_sr || 0) * 100)}%</td><td>${ep.grad_steps}</td></tr>`
      )
      .join("");

    const lrProcBadge = document.getElementById("rl-learner-proc-badge");
    if (lrProcBadge) {
      if (lr.connected) lrProcBadge.textContent = "ZMQ 연결됨 (실행 중)";
      else if (lr.process_running) lrProcBadge.textContent = "초기화 중 (Offline Buffer / DINOv2 로딩...)";
      else lrProcBadge.textContent = "프로세스 중지됨";
    }
    const lrLogsEl = document.getElementById("rl-learner-logs");
    if (lrLogsEl) {
      const lrLines = lr.logs || [];
      const nextLrText = lrLines.length
        ? lrLines.slice(-120).join("\n")
        : "Learner 시작 시 초기화(Offline Buffer/캐시·DINOv2·Critic Warmup) 및 학습 로그가 여기에 표시됩니다.";
      if (lrLogsEl.textContent !== nextLrText) {
        const hadContent = lrLogsEl.textContent.length > 0;
        const nearBottom = lrLogsEl.scrollHeight - lrLogsEl.scrollTop - lrLogsEl.clientHeight <= 40;
        lrLogsEl.textContent = nextLrText;
        if (!hadContent || nearBottom) {
          lrLogsEl.scrollTop = lrLogsEl.scrollHeight;
        }
      }
    }
  } catch (e) {
    // ignore transient poll failures
  } finally {
    if (myPollSeq === _pollStateSeq) _pollInFlight = false;
    scheduleNextPoll(600);
  }
}

// ===========================================================================
// TAB 5: Data Viewer (Saved Images + State Solid / Action Dashed Charts)
// ===========================================================================
const DV_JOINT_COLORS = [
  "#38bdf8", // J1 sky
  "#f97316", // J2 orange
  "#4ade80", // J3 green
  "#c084fc", // J4 purple
  "#facc15", // J5 yellow
  "#f43f5e", // J6 rose
  "#2dd4bf", // Grip teal
];

const dv = {
  initialized: false,
  datasetDir: "",
  episodes: [],
  episodeName: "",
  data: null,
  step: 0,
  playing: false,
  playStartWall: 0,
  playStartStep: 0,
  rafId: null,
  visibleArmJoints: [true, true, true, true, true, true],
  frameCache: new Map(),
  selectedEpisodes: new Set(),
  loadToken: 0,
};

function dvIsActive() {
  const panel = document.getElementById("tab-viewer");
  return Boolean(panel && panel.classList.contains("active"));
}

function baseEvalIsActive() {
  const panel = document.getElementById("tab-base-eval");
  return Boolean(panel && panel.classList.contains("active"));
}

function dvOnTabActivated() {
  if (!dv.initialized) {
    dvLoadDatasets(false);
  } else {
    requestAnimationFrame(() => dvDrawCharts());
  }
}

function _dvSetMeta(msg, isError = false) {
  const el = document.getElementById("dv-ep-meta");
  if (!el) return;
  el.textContent = msg;
  el.style.color = isError ? "#fecaca" : "";
}

async function dvLoadDatasets(forceReload = false) {
  try {
    const resp = await fetch("/api/data_viewer/datasets");
    const res = await resp.json();
    if (!resp.ok || !res.ok) {
      _dvSetMeta(res.error || "데이터셋 목록을 불러오지 못했습니다.", true);
      return;
    }
    const sel = document.getElementById("dv-dataset-select");
    if (forceReload && sel) {
      sel.dataset.optionsSig = "";
    }
    _syncPathSelect("dv-dataset-select", res.datasets || [], res.default_dir || "");
    const wasInit = dv.initialized;
    dv.initialized = true;
    if (!wasInit || forceReload) {
      await dvLoadEpisodes();
    }
  } catch (err) {
    _dvSetMeta(`데이터셋 목록 조회 오류: ${err}`, true);
  }
}

function onDvDatasetChange() {
  onPathSelectChange("dv-dataset-select");
  const sel = document.getElementById("dv-dataset-select");
  if (sel && sel.value !== _CUSTOM_PATH_SENTINEL) {
    dvLoadEpisodes();
  }
}

function _dvClearCanvasPlaceholder(canvasId, msg) {
  const c = document.getElementById(canvasId);
  if (!c) return;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#070b14";
  ctx.fillRect(0, 0, c.width, c.height);
  if (msg) {
    ctx.fillStyle = "#64748b";
    ctx.font = "12px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(msg, c.width / 2, c.height / 2);
    ctx.textAlign = "left";
  }
}

async function dvLoadEpisodes(preferredIndex = null) {
  dvPause();
  const dir = getSelectedPath("dv-dataset-select");
  const epSel = document.getElementById("dv-episode-select");
  dv.selectedEpisodes.clear();
  if (!dir) {
    _dvSetMeta("데이터셋 경로를 선택하세요.");
    dvRenderEpisodeList();
    dvUpdateDeleteButtons();
    return;
  }
  try {
    const resp = await fetch(`/api/data_viewer/episodes?dir=${encodeURIComponent(dir)}`);
    const res = await resp.json();
    if (!resp.ok || !res.ok) {
      _dvSetMeta(res.error || `경로를 열 수 없습니다: ${dir}`, true);
      if (epSel) epSel.innerHTML = "";
      dv.episodes = [];
      dv.episodeName = "";
      dv.data = null;
      _dvClearCanvasPlaceholder("dv-cam-main", "No Data");
      _dvClearCanvasPlaceholder("dv-cam-wrist", "No Data");
      dvRenderEpisodeList();
      dvUpdateDeleteButtons();
      dvDrawCharts();
      return;
    }

    const prevEp = epSel ? epSel.value : "";
    dv.datasetDir = res.dataset_dir_rel || dir;
    dv.episodes = res.episodes || [];
    if (epSel) {
      epSel.innerHTML = dv.episodes
        .map((ep) => {
          const st = ep.steps != null ? `${ep.steps} steps` : "-";
          const dur = ep.duration_s != null ? ` · ${ep.duration_s.toFixed(1)}s` : "";
          return `<option value="${ep.filename}">${ep.filename} (${st}${dur} · ${ep.size_mb.toFixed(2)} MB)</option>`;
        })
        .join("");
      if (preferredIndex !== null && dv.episodes.length > 0) {
        const idx = Math.max(0, Math.min(dv.episodes.length - 1, Number(preferredIndex)));
        epSel.selectedIndex = idx;
      } else if (prevEp && dv.episodes.some((e) => e.filename === prevEp)) {
        epSel.value = prevEp;
      } else if (dv.episodes.length > 0) {
        epSel.value = dv.episodes[0].filename;
      }
    }

    if (dv.episodes.length === 0) {
      dv.episodeName = "";
      dv.data = null;
      _dvSetMeta(`${dv.datasetDir}: 저장된 .npz 에피소드가 없습니다.`);
      _dvClearCanvasPlaceholder("dv-cam-main", "Empty Dataset");
      _dvClearCanvasPlaceholder("dv-cam-wrist", "Empty Dataset");
      document.getElementById("dv-step-table").innerHTML = "";
      const timeLbl = document.getElementById("dv-time-label");
      if (timeLbl) timeLbl.textContent = "Step 0 / 0 (0.00s / 0.00s)";
      const badge = document.getElementById("dv-step-badge");
      if (badge) badge.textContent = "t = -";
      const scrubber = document.getElementById("dv-scrubber");
      if (scrubber) {
        scrubber.max = "0";
        scrubber.value = "0";
      }
      dvRenderEpisodeList();
      dvUpdateDeleteButtons();
      dvDrawCharts();
      return;
    }

    dvRenderEpisodeList();
    dvUpdateDeleteButtons();
    await dvLoadSelectedEpisode();
  } catch (err) {
    _dvSetMeta(`에피소드 목록 조회 실패: ${err}`, true);
  }
}

function dvRenderEpisodeList() {
  const box = document.getElementById("dv-episode-list");
  if (!box) return;
  box.innerHTML = "";
  if (!dv.episodes || dv.episodes.length === 0) {
    const empty = document.createElement("div");
    empty.className = "muted";
    empty.style.padding = "6px";
    empty.textContent = "저장된 에피소드가 없습니다.";
    box.appendChild(empty);
    return;
  }

  dv.episodes.forEach((ep) => {
    const row = document.createElement("div");
    row.className = "dv-ep-row" + (ep.filename === dv.episodeName ? " active" : "");

    const chk = document.createElement("input");
    chk.type = "checkbox";
    chk.checked = dv.selectedEpisodes.has(ep.filename);
    chk.addEventListener("change", () => {
      if (chk.checked) dv.selectedEpisodes.add(ep.filename);
      else dv.selectedEpisodes.delete(ep.filename);
      dvUpdateDeleteButtons();
    });

    const info = document.createElement("span");
    info.className = "dv-ep-info";
    const st = ep.steps != null ? `${ep.steps} steps` : "-";
    const dur = ep.duration_s != null ? ` · ${ep.duration_s.toFixed(1)}s` : "";
    info.textContent = `${ep.filename} (${st}${dur} · ${ep.size_mb.toFixed(2)} MB)`;
    info.title = "클릭하여 이 에피소드 보기";
    info.addEventListener("click", () => {
      const epSel = document.getElementById("dv-episode-select");
      if (epSel) {
        epSel.value = ep.filename;
        dvLoadSelectedEpisode();
      }
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn btn-danger btn-xs";
    delBtn.textContent = "삭제";
    delBtn.addEventListener("click", () => dvDeleteEpisodes([ep.filename]));

    row.appendChild(chk);
    row.appendChild(info);
    row.appendChild(delBtn);
    box.appendChild(row);
  });
}

function dvUpdateDeleteButtons() {
  const selBtn = document.getElementById("dv-delete-selected-btn");
  if (selBtn) {
    const n = dv.selectedEpisodes.size;
    selBtn.textContent = `선택 삭제 (${n}개)`;
    selBtn.disabled = n === 0;
  }
  const curBtn = document.getElementById("dv-delete-current-btn");
  if (curBtn) {
    curBtn.disabled = !dv.episodeName;
  }
}

function dvSelectAllEpisodes(checked) {
  dv.selectedEpisodes.clear();
  if (checked) {
    dv.episodes.forEach((ep) => dv.selectedEpisodes.add(ep.filename));
  }
  dvRenderEpisodeList();
  dvUpdateDeleteButtons();
}

function dvDeleteCurrentEpisode() {
  if (!dv.episodeName) return;
  dvDeleteEpisodes([dv.episodeName]);
}

function dvDeleteSelectedEpisodes() {
  const list = Array.from(dv.selectedEpisodes);
  if (list.length === 0) return;
  dvDeleteEpisodes(list);
}

async function dvDeleteEpisodes(filenames) {
  if (!dv.datasetDir || !filenames || filenames.length === 0) return;
  const preview = filenames.slice(0, 5).join(", ") + (filenames.length > 5 ? ` 외 ${filenames.length - 5}개` : "");
  const ok = window.confirm(
    `${dv.datasetDir}에서 ${filenames.length}개 에피소드(${preview})를 삭제할까요?\n` +
    `삭제 후 남은 에피소드는 0000번부터 재정렬되며 meta.json 통계가 다시 계산됩니다.`
  );
  if (!ok) return;

  dvPause();
  const epSel = document.getElementById("dv-episode-select");
  const prevIdx = epSel && epSel.selectedIndex >= 0 ? epSel.selectedIndex : 0;

  try {
    const resp = await fetch("/api/data_viewer/delete_episodes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dir: dv.datasetDir, episodes: filenames }),
    });
    const res = await resp.json();
    if (!resp.ok || !res.ok) {
      setAlert(res.error || `에피소드 삭제 실패 (${resp.status})`, true);
      return;
    }

    dv.frameCache.clear();
    dv.selectedEpisodes.clear();
    setAlert(`${res.deleted_count}개 에피소드 삭제 완료 (남은 ${res.num_episodes}개)`);

    // Refresh dataset counts without resetting selected directory
    try {
      const dsResp = await fetch("/api/data_viewer/datasets");
      const dsRes = await dsResp.json();
      if (dsResp.ok && dsRes.ok) {
        const dsSel = document.getElementById("dv-dataset-select");
        if (dsSel) dsSel.dataset.optionsSig = "";
        _syncPathSelect("dv-dataset-select", dsRes.datasets || [], dv.datasetDir);
      }
    } catch (_) {
      // ignore dataset dropdown metadata refresh errors
    }

    await dvLoadEpisodes(prevIdx);
    await pollState({ force: true });
  } catch (err) {
    setAlert(`에피소드 삭제 요청 오류: ${err}`, true);
  }
}

function dvSwitchEpisode(delta) {
  const sel = document.getElementById("dv-episode-select");
  if (!sel || sel.options.length === 0) return;
  const next = Math.max(0, Math.min(sel.options.length - 1, sel.selectedIndex + delta));
  if (next !== sel.selectedIndex) {
    sel.selectedIndex = next;
    dvLoadSelectedEpisode();
  }
}

async function dvLoadSelectedEpisode() {
  dvPause();
  const sel = document.getElementById("dv-episode-select");
  if (!sel || !sel.value) return;
  const epName = sel.value;
  const token = ++dv.loadToken;
  dv.frameCache.clear();
  _dvSetMeta(`로딩 중: ${dv.datasetDir} / ${epName} ...`);

  try {
    const url = `/api/data_viewer/episode?dir=${encodeURIComponent(dv.datasetDir)}&episode=${encodeURIComponent(epName)}`;
    const resp = await fetch(url);
    const res = await resp.json();
    if (token !== dv.loadToken) return;
    if (!resp.ok || !res.ok) {
      _dvSetMeta(res.error || `에피소드 로드 실패: ${epName}`, true);
      dv.data = null;
      return;
    }

    dv.episodeName = res.episode;
    dv.data = res;
    dvRenderEpisodeList();
    dvUpdateDeleteButtons();

    const armCount = res.state_dim > 1 ? res.state_dim - 1 : res.state_dim;
    if (dv.visibleArmJoints.length !== armCount) {
      dv.visibleArmJoints = Array.from({ length: armCount }, () => true);
    }
    dvRenderJointToggles();

    const scrubber = document.getElementById("dv-scrubber");
    if (scrubber) {
      scrubber.min = "0";
      scrubber.max = String(Math.max(0, res.num_steps - 1));
      scrubber.value = "0";
    }

    const durS = res.fps > 0 ? ((Math.max(0, res.num_steps - 1)) / res.fps).toFixed(2) : "0.00";
    _dvSetMeta(
      `${res.dataset_dir_rel} / ${res.episode} · ${res.num_steps} steps @ ${res.fps} Hz (${durS}s)` +
      ` · State ${res.state_dim}D${res.has_actions ? ` / Action ${res.action_dim}D` : " (Action 없음)"}`
    );

    dvSetStep(0);
  } catch (err) {
    if (token === dv.loadToken) {
      _dvSetMeta(`에피소드 로드 오류: ${err}`, true);
    }
  }
}

function dvRenderJointToggles() {
  const wrap = document.getElementById("dv-joint-toggles");
  if (!wrap || !dv.data) return;
  wrap.innerHTML = "";
  const labels = dv.data.joint_labels || [];
  const armCount = dv.data.state_dim > 1 ? dv.data.state_dim - 1 : dv.data.state_dim;

  for (let j = 0; j < armCount; j++) {
    const color = DV_JOINT_COLORS[j % DV_JOINT_COLORS.length];
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "dv-joint-chip" + (dv.visibleArmJoints[j] ? "" : " off");
    btn.style.borderColor = dv.visibleArmJoints[j] ? color : "";
    btn.title = "클릭: 켜기/끄기 · Shift+클릭 또는 더블클릭: 단독 보기";
    btn.innerHTML = `<span class="dv-swatch" style="background:${color};margin-right:0"></span>${labels[j] || `J${j + 1}`}`;
    btn.addEventListener("click", (e) => {
      if (e.shiftKey) {
        _dvSoloArmJoint(j);
      } else {
        dv.visibleArmJoints[j] = !dv.visibleArmJoints[j];
        dvRenderJointToggles();
        dvDrawCharts();
      }
    });
    btn.addEventListener("dblclick", () => _dvSoloArmJoint(j));
    wrap.appendChild(btn);
  }

  const allBtn = document.createElement("button");
  allBtn.type = "button";
  allBtn.className = "dv-joint-chip";
  allBtn.textContent = "전체";
  allBtn.addEventListener("click", () => {
    dv.visibleArmJoints = dv.visibleArmJoints.map(() => true);
    dvRenderJointToggles();
    dvDrawCharts();
  });
  wrap.appendChild(allBtn);
}

function _dvSoloArmJoint(idx) {
  const onlyThis = dv.visibleArmJoints.every((v, i) => (i === idx ? v : !v));
  dv.visibleArmJoints = dv.visibleArmJoints.map((_, i) => (onlyThis ? true : i === idx));
  dvRenderJointToggles();
  dvDrawCharts();
}

function dvFrameUrl(cam, step) {
  return (
    `/api/data_viewer/frame?dir=${encodeURIComponent(dv.datasetDir)}` +
    `&episode=${encodeURIComponent(dv.episodeName)}` +
    `&cam=${encodeURIComponent(cam)}&step=${step}`
  );
}

function _dvDrawFrameOnCanvas(canvasId, img) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  const showCrop = document.getElementById("dv-show-crop")?.checked;
  if (showCrop) {
    const margin = Math.round((canvas.width * ((128 - 112) / 128)) / 2);
    ctx.save();
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 2;
    ctx.strokeRect(
      margin + 0.5,
      margin + 0.5,
      canvas.width - 2 * margin - 1,
      canvas.height - 2 * margin - 1
    );
    ctx.restore();
  }
}

function _dvLoadAndDrawCam(cam, canvasId, step, epKey) {
  if (!dv.data) return;
  const hasCam = cam === "main" ? dv.data.has_main : dv.data.has_wrist;
  if (!hasCam) {
    _dvClearCanvasPlaceholder(canvasId, `${cam.toUpperCase()} N/A`);
    return;
  }
  const cacheKey = `${epKey}|${cam}|${step}`;
  const cached = dv.frameCache.get(cacheKey);
  if (cached && cached.loaded) {
    _dvDrawFrameOnCanvas(canvasId, cached.img);
    return;
  }
  if (cached) return;

  const img = new Image();
  const entry = { img, loaded: false };
  dv.frameCache.set(cacheKey, entry);
  img.onload = () => {
    entry.loaded = true;
    if (`${dv.datasetDir}|${dv.episodeName}` === epKey && dv.step === step) {
      _dvDrawFrameOnCanvas(canvasId, img);
    }
  };
  img.src = dvFrameUrl(cam, step);
}

function _dvPrefetchCam(cam, step, epKey) {
  if (!dv.data || step < 0 || step >= dv.data.num_steps) return;
  const hasCam = cam === "main" ? dv.data.has_main : dv.data.has_wrist;
  if (!hasCam) return;
  const cacheKey = `${epKey}|${cam}|${step}`;
  if (dv.frameCache.has(cacheKey)) return;
  const img = new Image();
  const entry = { img, loaded: false };
  dv.frameCache.set(cacheKey, entry);
  img.onload = () => {
    entry.loaded = true;
  };
  img.src = dvFrameUrl(cam, step);
}

function dvRenderImages(step) {
  if (!dv.data) return;
  const epKey = `${dv.datasetDir}|${dv.episodeName}`;
  _dvLoadAndDrawCam("main", "dv-cam-main", step, epKey);
  _dvLoadAndDrawCam("wrist", "dv-cam-wrist", step, epKey);
  _dvPrefetchCam("main", step + 1, epKey);
  _dvPrefetchCam("wrist", step + 1, epKey);
  _dvPrefetchCam("main", step + 2, epKey);
  _dvPrefetchCam("wrist", step + 2, epKey);
}

function dvRedrawCurrentFrames() {
  dvRenderImages(dv.step);
}

function dvUpdateStepReadout(step) {
  if (!dv.data) return;
  const total = dv.data.num_steps;
  const fps = dv.data.fps || 20.0;
  const curS = (step / fps).toFixed(2);
  const totS = ((Math.max(0, total - 1)) / fps).toFixed(2);
  const lbl = document.getElementById("dv-time-label");
  if (lbl) lbl.textContent = `Step ${step} / ${Math.max(0, total - 1)} (${curS}s / ${totS}s)`;
  const badge = document.getElementById("dv-step-badge");
  if (badge) badge.textContent = `t = ${step}`;

  const tbody = document.getElementById("dv-step-table");
  if (!tbody) return;
  const stRow = dv.data.states[step] || [];
  const acRow = dv.data.actions ? dv.data.actions[step] : null;
  const labels = dv.data.joint_labels || [];

  tbody.innerHTML = stRow
    .map((sVal, j) => {
      const color = DV_JOINT_COLORS[j % DV_JOINT_COLORS.length];
      const name = labels[j] || `D${j}`;
      const aVal = acRow && j < acRow.length ? acRow[j] : null;
      const diff = aVal != null ? (aVal - sVal).toFixed(2) : "-";
      return (
        `<tr>` +
        `<td><span class="dv-swatch" style="background:${color}"></span><strong>${name}</strong></td>` +
        `<td>${sVal.toFixed(2)}</td>` +
        `<td>${aVal != null ? aVal.toFixed(2) : "-"}</td>` +
        `<td class="muted">${diff}</td>` +
        `</tr>`
      );
    })
    .join("");
}

function dvSetStep(step) {
  if (!dv.data || dv.data.num_steps <= 0) return;
  const maxStep = dv.data.num_steps - 1;
  dv.step = Math.max(0, Math.min(maxStep, Math.round(step)));
  const scrubber = document.getElementById("dv-scrubber");
  if (scrubber) scrubber.value = String(dv.step);
  dvUpdateStepReadout(dv.step);
  dvRenderImages(dv.step);
  dvDrawCharts();
}

function dvStepDelta(delta) {
  dvPause();
  dvSetStep(dv.step + delta);
}

function dvSetStepEnd() {
  if (!dv.data) return;
  dvPause();
  dvSetStep(dv.data.num_steps - 1);
}

function dvOnScrub(val) {
  dvPause();
  dvSetStep(Number(val));
}

function dvRestartPlayClock() {
  if (!dv.playing) return;
  dv.playStartWall = performance.now();
  dv.playStartStep = dv.step;
}

function _dvUpdatePlayBtn() {
  const btn = document.getElementById("dv-play-btn");
  if (btn) btn.textContent = dv.playing ? "⏸ 일시정지" : "▶ 재생";
}

function dvPlay() {
  if (!dv.data || dv.data.num_steps <= 1) return;
  if (dv.step >= dv.data.num_steps - 1) {
    dvSetStep(0);
  }
  dv.playing = true;
  dv.playStartWall = performance.now();
  dv.playStartStep = dv.step;
  _dvUpdatePlayBtn();

  const tick = (now) => {
    if (!dv.playing || !dv.data) return;
    const speed = Number(document.getElementById("dv-speed")?.value || 1);
    const fps = dv.data.fps || 20.0;
    const elapsedS = (now - dv.playStartWall) / 1000.0;
    const rawStep = Math.floor(dv.playStartStep + elapsedS * fps * speed);
    const maxStep = dv.data.num_steps - 1;

    if (rawStep >= maxStep) {
      const loop = document.getElementById("dv-loop")?.checked;
      if (loop) {
        dv.playStartWall = now;
        dv.playStartStep = 0;
        if (dv.step !== 0) dvSetStep(0);
      } else {
        dvSetStep(maxStep);
        dvPause();
        return;
      }
    } else if (rawStep !== dv.step) {
      dvSetStep(rawStep);
    }
    dv.rafId = requestAnimationFrame(tick);
  };
  dv.rafId = requestAnimationFrame(tick);
}

function dvPause() {
  dv.playing = false;
  if (dv.rafId != null) {
    cancelAnimationFrame(dv.rafId);
    dv.rafId = null;
  }
  _dvUpdatePlayBtn();
}

function dvTogglePlay() {
  if (dv.playing) dvPause();
  else dvPlay();
}

function dvDrawTrajectoryChart(canvasId, jointIndices, emptyMsg) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;

  const dpr = window.devicePixelRatio || 1;
  const W = Math.round(rect.width);
  const H = Math.round(rect.height);
  const targetW = Math.round(W * dpr);
  const targetH = Math.round(H * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const padL = 48;
  const padR = 16;
  const padT = 14;
  const padB = 22;
  const plotW = Math.max(1, W - padL - padR);
  const plotH = Math.max(1, H - padT - padB);

  if (!dv.data || dv.data.num_steps === 0 || jointIndices.length === 0) {
    canvas._dvPlot = null;
    ctx.fillStyle = "#64748b";
    ctx.font = "12px sans-serif";
    ctx.fillText(emptyMsg || "표시할 데이터가 없습니다.", padL + 12, H / 2);
    return;
  }

  const N = dv.data.num_steps;
  const states = dv.data.states;
  const actions = dv.data.actions;
  const showState = document.getElementById("dv-show-state")?.checked ?? true;
  const showAction = (document.getElementById("dv-show-action")?.checked ?? true) && Boolean(actions);

  let yMin = Infinity;
  let yMax = -Infinity;
  for (let t = 0; t < N; t++) {
    for (const j of jointIndices) {
      if (showState && j < states[t].length) {
        const v = states[t][j];
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }
      if (showAction && j < actions[t].length) {
        const v = actions[t][j];
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }
    }
  }
  if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
    yMin = -10;
    yMax = 10;
  }
  const span = Math.max(5.0, yMax - yMin);
  yMin -= span * 0.08;
  yMax += span * 0.08;

  const xFor = (t) => (N <= 1 ? padL + plotW / 2 : padL + (t / (N - 1)) * plotW);
  const yFor = (v) => padT + plotH * (1 - (v - yMin) / (yMax - yMin));
  canvas._dvPlot = { padL, padR, plotW, numSteps: N };

  // Horizontal grid + Y labels
  ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
  [0, 0.25, 0.5, 0.75, 1.0].forEach((frac) => {
    const val = yMin + frac * (yMax - yMin);
    const y = yFor(val);
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "right";
    ctx.fillText(`${val.toFixed(0)}°`, padL - 6, y + 3);
  });

  // Zero reference line
  if (yMin < 0 && yMax > 0) {
    const y0 = yFor(0);
    ctx.save();
    ctx.strokeStyle = "#334155";
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, y0);
    ctx.lineTo(W - padR, y0);
    ctx.stroke();
    ctx.restore();
  }

  // X-axis timestep ticks
  const tickCount = Math.min(8, Math.max(2, Math.floor(plotW / 80)));
  ctx.fillStyle = "#94a3b8";
  ctx.textAlign = "center";
  for (let k = 0; k < tickCount; k++) {
    const t = N <= 1 ? 0 : Math.round((k / (tickCount - 1)) * (N - 1));
    ctx.fillText(String(t), xFor(t), H - 6);
  }
  ctx.textAlign = "left";

  // Series curves (State: solid, Action: dashed, matching color per joint)
  for (const j of jointIndices) {
    const color = DV_JOINT_COLORS[j % DV_JOINT_COLORS.length];
    if (showState) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.setLineDash([]);
      ctx.beginPath();
      for (let t = 0; t < N; t++) {
        const x = xFor(t);
        const y = yFor(states[t][j]);
        if (t === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    }
    if (showAction) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      for (let t = 0; t < N; t++) {
        const x = xFor(t);
        const y = yFor(actions[t][j]);
        if (t === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    }
  }

  // Vertical playhead + current step markers
  const cur = Math.max(0, Math.min(N - 1, dv.step));
  const xCur = xFor(cur);
  ctx.save();
  ctx.strokeStyle = "rgba(226, 232, 240, 0.85)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(xCur, padT);
  ctx.lineTo(xCur, padT + plotH);
  ctx.stroke();
  ctx.restore();

  for (const j of jointIndices) {
    const color = DV_JOINT_COLORS[j % DV_JOINT_COLORS.length];
    if (showState) {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(xCur, yFor(states[cur][j]), 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
    if (showAction) {
      ctx.fillStyle = "#070b14";
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(xCur, yFor(actions[cur][j]), 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }
}

function dvDrawCharts() {
  if (!dvIsActive()) return;
  if (!dv.data) {
    dvDrawTrajectoryChart("dv-arm-chart", [], "에피소드를 선택하면 J1–J6 그래프가 표시됩니다.");
    dvDrawTrajectoryChart("dv-grip-chart", [], "에피소드를 선택하면 Grip 그래프가 표시됩니다.");
    return;
  }
  const dim = dv.data.state_dim;
  const armEnd = dim > 1 ? dim - 1 : dim;
  const armIndices = [];
  for (let j = 0; j < armEnd; j++) {
    if (dv.visibleArmJoints[j]) armIndices.push(j);
  }
  dvDrawTrajectoryChart(
    "dv-arm-chart",
    armIndices,
    armIndices.length === 0 ? "상단 Joint chip에서 1개 이상의 관절을 선택하세요." : ""
  );
  const gripIndices = dim > 1 ? [dim - 1] : [];
  dvDrawTrajectoryChart("dv-grip-chart", gripIndices, "Gripper 채널 없음");
}

function _dvAttachChartScrubber(canvasId) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  let dragging = false;

  const scrubFromClientX = (clientX) => {
    const plot = canvas._dvPlot;
    if (!plot || plot.numSteps <= 1) return;
    const rect = canvas.getBoundingClientRect();
    const px = clientX - rect.left;
    const frac = Math.max(0, Math.min(1, (px - plot.padL) / plot.plotW));
    dvSetStep(Math.round(frac * (plot.numSteps - 1)));
  };

  canvas.addEventListener("pointerdown", (e) => {
    if (!dv.data) return;
    dragging = true;
    canvas.setPointerCapture(e.pointerId);
    dvPause();
    scrubFromClientX(e.clientX);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    scrubFromClientX(e.clientX);
  });
  const stopDrag = (e) => {
    if (!dragging) return;
    dragging = false;
    try {
      canvas.releasePointerCapture(e.pointerId);
    } catch (_) {
      // ignore if capture was already released
    }
  };
  canvas.addEventListener("pointerup", stopDrag);
  canvas.addEventListener("pointercancel", stopDrag);
}

_dvAttachChartScrubber("dv-arm-chart");
_dvAttachChartScrubber("dv-grip-chart");
window.addEventListener("resize", () => {
  if (dvIsActive()) dvDrawCharts();
});

document.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
  if (dvIsActive()) {
    if (e.code === "Space" || e.key === " ") {
      e.preventDefault();
      dvTogglePlay();
      return;
    }
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      dvStepDelta(e.shiftKey ? -10 : -1);
      return;
    }
    if (e.key === "ArrowRight") {
      e.preventDefault();
      dvStepDelta(e.shiftKey ? 10 : 1);
      return;
    }
    return;
  }
  const keyLower = e.key.toLowerCase();
  if (baseEvalIsActive()) {
    if (keyLower === "s") judgeBaseEval("success");
    else if (keyLower === "f") judgeBaseEval("failed");
    else if (keyLower === "x") judgeBaseEval("discarded");
    return;
  }
  if (rlEvalIsActive()) {
    if (keyLower === "s") judgeRlEval("success");
    else if (keyLower === "f") judgeRlEval("failed");
    else if (keyLower === "x") judgeRlEval("discarded");
    return;
  }
  if (keyLower === "s") judgeEpisode("success");
  else if (keyLower === "f") judgeEpisode("failed");
  else if (keyLower === "x") judgeEpisode("discarded");
});

onNoiseSpaceChange();
pollState();
