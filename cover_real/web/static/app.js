let _initializedDefaults = false;

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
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
    await pollState();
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

  if (defaultVal && !seen.has(defaultVal)) {
    options.unshift({ value: defaultVal, label: `${defaultVal} (기본값)` });
    seen.add(defaultVal);
  }
  options.push({ value: _CUSTOM_PATH_SENTINEL, label: "직접 입력..." });

  const sig = JSON.stringify(options);
  const defChanged = Boolean(defaultVal && sel.dataset.syncedDefault && sel.dataset.syncedDefault !== defaultVal);
  if (defaultVal) sel.dataset.syncedDefault = defaultVal;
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
    await pollState();
  }
}

function startLaneTrain() {
  apiPost("/api/compute/train_lane_start", {
    mode: document.getElementById("lane-mode").value,
    z_dim: Number(document.getElementById("lane-zdim").value),
    epochs: Number(document.getElementById("lane-epochs").value),
    dataset_dir: getSelectedPath("lane-dataset-dir"),
    save_dir: getSelectedPath("lane-save-dir"),
  });
}

function startBcTrain() {
  apiPost("/api/compute/train_bc_start", {
    steps: Number(document.getElementById("bc-steps").value),
    batch_size: Number(document.getElementById("bc-batch").value),
    dataset_dir: getSelectedPath("bc-dataset-dir"),
    output_path: getSelectedPath("bc-output-path"),
  });
}

function startLearner() {
  apiPost("/api/compute/learner_start", {
    resume: document.getElementById("rl-resume").checked,
    warmup_mode: document.getElementById("rl-warmup-mode").value,
    warmup_pure_base_episodes: Number(document.getElementById("rl-pure-eps").value),
    random_action_noise_scale: Number(document.getElementById("rl-noise-scale").value),
    learning_starts: Number(document.getElementById("rl-learning-starts").value),
    target_utd: Number(document.getElementById("rl-utd").value),
    e2c_mode: document.getElementById("rl-e2c-mode").value,
    moving_avg_window: Number(document.getElementById("rl-ma-window").value),
    dataset_dir: getSelectedPath("rl-dataset-dir"),
    bc_ckpt: getSelectedPath("rl-bc-ckpt"),
    e2c_dir: getSelectedPath("rl-e2c-dir"),
    work_dir: getSelectedPath("rl-work-dir"),
  });
}

function applyLiveWarmup(forceFinish) {
  apiPost("/api/compute/learner_set_warmup", {
    warmup_mode: document.getElementById("rl-warmup-mode").value,
    warmup_pure_base_episodes: Number(document.getElementById("rl-pure-eps").value),
    random_action_noise_scale: Number(document.getElementById("rl-noise-scale").value),
    force_finish_warmup: Boolean(forceFinish),
  });
}

function connectActorToLearner() {
  apiPost("/api/robot/rl_connect_learner", {
    host: document.getElementById("rl-learner-host").value.trim() || undefined,
  });
}

function startRollout(kind) { apiPost("/api/robot/rl_start_episode", { rollout_kind: kind }); }
function judgeEpisode(outcome) { apiPost("/api/robot/rl_judge", { outcome }); }

function drawSuccessChart(history) {
  const canvas = document.getElementById("sr-chart");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const padL = 36, padR = 12, padT = 14, padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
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

  if (!history || history.length === 0) {
    ctx.fillStyle = "#64748b";
    ctx.font = "12px sans-serif";
    ctx.fillText("아직 기록된 RL 에피소드가 없습니다.", padL + 20, H / 2);
    return;
  }

  const n = history.length;
  const xFor = (i) => (n === 1 ? padL + plotW / 2 : padL + (i / (n - 1)) * plotW);
  const yFor = (v) => padT + plotH * (1 - Math.max(0, Math.min(1, v)));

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

  drawLine("baseline_sr", "#94a3b8", true);
  drawLine("moving_avg_20_sr", "#f59e0b", false);
  drawLine("moving_avg_sr", "#10b981", false);

  history.forEach((ep, i) => {
    ctx.fillStyle = ep.success ? "#34d399" : "#f87171";
    ctx.beginPath();
    ctx.arc(xFor(i), yFor(ep.success ? 1 : 0), 3, 0, Math.PI * 2);
    ctx.fill();
  });
}

async function pollState() {
  try {
    const resp = await fetch("/api/state");
    if (!resp.ok) return;
    const data = await resp.json();
    const taskName = data.task_name || (data.config && data.config.task_name) || "piper_task";

    document.getElementById("role-badge").textContent = `role: ${data.role}`;
    if (data.role === "server") {
      document.getElementById("live-monitor").classList.add("hidden");
    }

    if (!_initializedDefaults) {
      _initializedDefaults = true;
      document.getElementById("hf-repo-id").value = data.default_hf_repo || "";
      document.getElementById("rl-learner-host").value = data.learner_host || "127.0.0.1";
      const algo = (data.config && data.config.algo) || {};
      if (algo.warmup_mode) document.getElementById("rl-warmup-mode").value = algo.warmup_mode;
      if (algo.warmup_pure_base_episodes !== undefined) document.getElementById("rl-pure-eps").value = algo.warmup_pure_base_episodes;
      if (algo.random_action_noise_scale !== undefined) document.getElementById("rl-noise-scale").value = algo.random_action_noise_scale;
      if (algo.learning_starts !== undefined) document.getElementById("rl-learning-starts").value = algo.learning_starts;
      if (algo.target_utd !== undefined) document.getElementById("rl-utd").value = algo.target_utd;
      if (algo.e2c_mode) document.getElementById("rl-e2c-mode").value = algo.e2c_mode;
      if (algo.moving_avg_window !== undefined) document.getElementById("rl-ma-window").value = algo.moving_avg_window;
      const e2c = (data.config && data.config.e2c) || {};
      if (e2c.mode) document.getElementById("lane-mode").value = e2c.mode;
      if (e2c.z_dim !== undefined) document.getElementById("lane-zdim").value = e2c.z_dim;
      if (e2c.epochs !== undefined) document.getElementById("lane-epochs").value = e2c.epochs;
      const bc = (data.config && data.config.bc) || {};
      if (bc.steps !== undefined) document.getElementById("bc-steps").value = bc.steps;
      if (bc.batch_size !== undefined) document.getElementById("bc-batch").value = bc.batch_size;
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
        r.state === "IDLE_READY" || r.state === "RL_RUNNING" || r.state === "DEMO_RECORDING" ? "ok" : ""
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
      document.getElementById("vr-clutch-badge").textContent =
        r.health.teleop && r.health.teleop.clutch_engaged ? "VR Clutch: ENGAGED" : "VR Clutch: OFF";

      const labels = ["J1", "J2", "J3", "J4", "J5", "J6", "Grip"];
      document.getElementById("joints-grid").innerHTML = (r.joints_deg || [])
        .map((v, i) => `<div class="joint-box"><span>${labels[i] || `D${i}`}</span><strong>${v.toFixed(1)}°</strong></div>`)
        .join("");

      document.getElementById("mini-mode").textContent = r.rollout ? r.rollout.episode_mode : "-";
      document.getElementById("mini-step").textContent = r.rollout ? `${r.rollout.step} / ${r.rollout.max_steps}` : "0 / 0";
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
      dataset_dir: `data/${taskName}`,
      e2c_dir: `checkpoints/${taskName}/e2c`,
      bc_ckpt: `checkpoints/${taskName}/bc_policy.pt`,
      work_dir: `outputs/${taskName}`,
    };

    if (c.artifacts) {
      const ds = c.artifacts.dataset || {};
      const avDs = c.artifacts.available_datasets || [];
      const avBc = c.artifacts.available_bc_ckpts || [];
      const avE2c = c.artifacts.available_e2c_dirs || [];
      const avWork = c.artifacts.available_work_dirs || [];
      document.getElementById("server-artifacts-box").textContent =
        `Server 기본 데이터셋: ${ds.exists ? `${ds.num_episodes} eps (${ds.total_frames} frames)` : "없음"}\n` +
        `LaNE(decoupled): ${c.artifacts.e2c_decoupled_ready ? "Ready" : "-"} | ` +
        `LaNE(unified): ${c.artifacts.e2c_unified_ready ? "Ready" : "-"} | ` +
        `Diffusion BC: ${c.artifacts.bc_ready ? "Ready" : "-"} | ` +
        `best_actor: ${c.artifacts.best_actor_ready ? "Ready" : "-"}\n` +
        `탐지된 리소스: Dataset ${avDs.length}개 · BC ckpt ${avBc.length}개 · E2C ${avE2c.length}개 · Work ${avWork.length}개`;

      const def = Object.assign({}, fallbackDefaults, c.artifacts.defaults || {});
      _syncPathSelect("lane-dataset-dir", avDs, def.dataset_dir);
      _syncPathSelect("lane-save-dir", avE2c, def.e2c_dir);
      _syncPathSelect("bc-dataset-dir", avDs, def.dataset_dir);
      _syncPathSelect("bc-output-path", avBc, def.bc_ckpt);
      _syncPathSelect("rl-dataset-dir", avDs, def.dataset_dir);
      _syncPathSelect("rl-bc-ckpt", avBc, def.bc_ckpt);
      _syncPathSelect("rl-e2c-dir", avE2c, def.e2c_dir);
      _syncPathSelect("rl-work-dir", avWork, def.work_dir);
    } else {
      document.getElementById("server-artifacts-box").textContent =
        "Server PC Web GUI 미연결 (--server-url 연결 시 Server 경로 목록 자동 표시)";
      _syncPathSelect("lane-dataset-dir", [], fallbackDefaults.dataset_dir);
      _syncPathSelect("lane-save-dir", [], fallbackDefaults.e2c_dir);
      _syncPathSelect("bc-dataset-dir", [], fallbackDefaults.dataset_dir);
      _syncPathSelect("bc-output-path", [], fallbackDefaults.bc_ckpt);
      _syncPathSelect("rl-dataset-dir", [], fallbackDefaults.dataset_dir);
      _syncPathSelect("rl-bc-ckpt", [], fallbackDefaults.bc_ckpt);
      _syncPathSelect("rl-e2c-dir", [], fallbackDefaults.e2c_dir);
      _syncPathSelect("rl-work-dir", [], fallbackDefaults.work_dir);
    }

    const job = c.active_job || c.last_job;
    if (job) {
      document.getElementById("job-progress-text").textContent =
        `${job.type} (${job.status}) ${job.current}/${job.total}` + (job.last_metric != null ? ` metric=${job.last_metric.toFixed(5)}` : "");
      document.getElementById("job-progress-bar").style.width = `${Math.round((job.progress || 0) * 100)}%`;
      document.getElementById("job-logs").textContent = (job.logs || []).slice(-40).join("\n");
    }

    document.getElementById("kpi-ma-w").textContent = `${Math.round((lr.moving_avg_sr || 0) * 100)}%`;
    document.getElementById("kpi-ma-20").textContent = `${Math.round((lr.moving_avg_20_sr || 0) * 100)}%`;
    document.getElementById("kpi-base-sr").textContent = `${Math.round((lr.baseline_sr || 0) * 100)}%`;
    document.getElementById("kpi-eval-sr").textContent = `${Math.round((lr.eval_sr || 0) * 100)}%`;
    document.getElementById("kpi-best-sr").textContent = `${Math.round((lr.best_ma_sr || 0) * 100)}%`;
    document.getElementById("kpi-steps").textContent = `${lr.online_steps || 0} / ${lr.grad_steps || 0}`;
    const lm = lr.latest_metrics || {};
    document.getElementById("kpi-losses").textContent =
      `${lm["train/critic_loss"] != null ? lm["train/critic_loss"].toFixed(3) : "-"} / ` +
      `${lm["train/actor_loss_total"] != null ? lm["train/actor_loss_total"].toFixed(3) : "-"}`;
    const ls = lr.learning_starts || 1;
    const wp = lr.warmup_done ? 100 : Math.min(99, Math.round(((lr.online_steps || 0) / ls) * 100));
    document.getElementById("kpi-warmup").textContent = lr.warmup_done ? "DONE" : `${wp}% (${lr.warmup_mode || "-"})`;

    const hist = lr.episode_history || [];
    drawSuccessChart(hist);
    document.getElementById("ep-history-body").innerHTML = hist
      .slice(-20)
      .reverse()
      .map(
        (ep) =>
          `<tr><td>${ep.ep_index}</td><td>${ep.mode}</td><td>${ep.outcome}</td><td>${ep.steps}</td>` +
          `<td>${Math.round((ep.moving_avg_sr || 0) * 100)}%</td><td>${ep.grad_steps}</td></tr>`
      )
      .join("");
  } catch (e) {
    // ignore transient poll failures
  }
}

document.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
  if (e.key === "s") judgeEpisode("success");
  else if (e.key === "f") judgeEpisode("failed");
  else if (e.key === "x") judgeEpisode("discarded");
});

setInterval(pollState, 600);
pollState();
