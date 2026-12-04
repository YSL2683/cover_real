#!/usr/bin/env python
"""Stage 14: Standalone Post-Training RL Policy Evaluation (No Learner Required).

Operator Controls (in IDLE):
  [c] = Start deterministic RL evaluation episode (eval_mode=True, zero noise)
  [r] = Safe reset (open gripper first -> move to eval_init)
  [q] = Quit cleanly and return arm to rest pose

Operator Controls (during RUNNING):
  [s] = Mark SUCCESS (+1.0) & return safely to eval_init
  [f] = Mark FAIL / STOP (0.0) & return safely to eval_init
  [x] = DISCARD episode & return safely to eval_init
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from cover_real.cameras import MockCamera, create_camera
from cover_real.config_loader import build_rl_configs, load_yaml_config
from cover_real.constants import CAMERA_KEYS, IMAGE_SIZE, PIPER_ACTION_DIM, STATE_KEY
from cover_real.envs import RealRobotEnv, ResidualEnvWrapper, build_safety_from_config
from cover_real.policies import load_policy
from cover_real.rl import (
    ActionScaler,
    ActorInferenceAgent,
    StateStandardizer,
    build_agent_cfg_from_dict,
    extract_actor_state_from_checkpoint,
)
from cover_real.robots import MockRobot, create_robot
from cover_real.runtime import KeyListener
from cover_real.web.robot_manager import (
    _resize_to_max_height,
    _sanitize_rl_ckpt_dir_name,
    _save_side_by_side_video,
)

_EVAL_TRIAL_RE = re.compile(r"^trial_(\d+)_")


def _resolve_candidate_path(raw: str | Path) -> Path:
    s = str(raw).strip()
    p = Path(s).expanduser()
    if p.exists():
        return p
    if s.startswith("/workspace/"):
        rel = REPO_ROOT / s[len("/workspace/") :]
        if rel.exists():
            return rel
    return p if p.is_absolute() else (REPO_ROOT / p)


def _next_trial_index(out_dir: Path) -> int:
    max_idx = 0
    if out_dir.exists():
        for entry in out_dir.iterdir():
            m = _EVAL_TRIAL_RE.match(entry.name)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved Residual RL checkpoint without Learner.")
    parser.add_argument("--config", type=str, default="configs/piper_pico_vr.yaml")
    parser.add_argument("--rl-ckpt", type=str, required=True, help="Path to RL checkpoint (best_actor.pt, agent_latest.pt, ...)")
    parser.add_argument("--bc-ckpt", type=str, default=None, help="Optional Base Diffusion BC checkpoint override")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Optional dataset dir fallback for legacy checkpoints")
    parser.add_argument("--ddim-steps", type=int, default=None, help="Override Base Policy DDIM inference steps")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max episode steps")
    parser.add_argument("--fp16-base", action="store_true", help="Run Base Diffusion policy in CUDA FP16")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mock", action="store_true", help="Use mock robot & cameras for dry-run verification")
    parser.add_argument(
        "--record-video",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save Main+Wrist MP4 eval videos under outputs/<task>/eval_videos/rl/",
    )
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    task_name = str(cfg.get("task_name", "piper_task"))
    rl_ckpt_path = _resolve_candidate_path(args.rl_ckpt)
    if not rl_ckpt_path.is_file():
        raise FileNotFoundError(f"RL checkpoint not found: {rl_ckpt_path}")

    ckpt_payload = torch.load(rl_ckpt_path, map_location="cpu", weights_only=False)
    actor_state = extract_actor_state_from_checkpoint(ckpt_payload)
    eval_meta = ckpt_payload.get("eval_meta") if isinstance(ckpt_payload.get("eval_meta"), dict) else {}

    run_meta: dict[str, Any] = {}
    for cand_meta in (rl_ckpt_path.parent.parent / "run_meta.json", rl_ckpt_path.parent / "run_meta.json"):
        if cand_meta.is_file():
            try:
                loaded = json.loads(cand_meta.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    run_meta = loaded
                    break
            except Exception:
                pass

    bc_candidates = [args.bc_ckpt, eval_meta.get("bc_ckpt"), run_meta.get("bc_ckpt")]
    bc_ckpt_path: Path | None = None
    for cand in bc_candidates:
        if not cand:
            continue
        p = _resolve_candidate_path(str(cand))
        if p.is_file():
            bc_ckpt_path = p
            break
    if bc_ckpt_path is None:
        base_cand = REPO_ROOT / "checkpoints" / task_name / "base" / "bc_policy.pt"
        legacy_cand = REPO_ROOT / "checkpoints" / task_name / "bc_policy.pt"
        bc_ckpt_path = legacy_cand if (not base_cand.is_file() and legacy_cand.is_file()) else base_cand
    if not bc_ckpt_path.is_file():
        raise FileNotFoundError(f"Base BC checkpoint not found: {bc_ckpt_path}")

    dataset_stats = eval_meta.get("dataset_stats") if isinstance(eval_meta.get("dataset_stats"), dict) else None
    if dataset_stats is None:
        for cand_ds in (args.dataset_dir, run_meta.get("dataset_dir"), f"data/{task_name}"):
            if not cand_ds:
                continue
            ds_p = _resolve_candidate_path(str(cand_ds))
            meta_p = ds_p / "meta.json"
            if meta_p.is_file():
                ds_meta = json.loads(meta_p.read_text(encoding="utf-8"))
                if isinstance(ds_meta, dict) and isinstance(ds_meta.get("stats"), dict):
                    dataset_stats = ds_meta["stats"]
                    break
    if not isinstance(dataset_stats, dict) or "action" not in dataset_stats or STATE_KEY not in dataset_stats:
        raise FileNotFoundError(
            "Dataset normalization stats not found in checkpoint eval_meta or dataset meta.json; pass --dataset-dir."
        )

    raw_agent_cfg = eval_meta.get("agent_cfg")
    if isinstance(raw_agent_cfg, dict):
        agent_cfg = build_agent_cfg_from_dict(raw_agent_cfg, device=args.device)
    else:
        agent_cfg, _ = build_rl_configs(cfg, device=args.device)
        if run_meta.get("action_scale") is not None:
            agent_cfg.actor.action_scale = float(run_meta["action_scale"])
        if run_meta.get("mask_gripper_residual") is not None:
            agent_cfg.actor.mask_gripper_residual = bool(run_meta["mask_gripper_residual"])

    eff_ddim = cfg.get("bc", {}).get("ddim_steps")
    for cand_ddim in (args.ddim_steps, eval_meta.get("ddim_steps"), run_meta.get("ddim_steps")):
        if cand_ddim is not None:
            eff_ddim = int(cand_ddim)
            break

    fp16_base = bool(args.fp16_base or cfg.get("fp16_base", False)) and torch.device(args.device).type == "cuda"
    base_policy = load_policy(bc_ckpt_path, device=args.device, ddim_steps=eff_ddim)
    base_policy.eval()

    state_dim = int(eval_meta.get("state_dim") or len(dataset_stats[STATE_KEY]["mean"]))
    action_dim = int(eval_meta.get("action_dim") or len(dataset_stats["action"]["min"]))
    action_scaler = ActionScaler.from_dataset_stats(
        dataset_stats["action"],
        action_scale=agent_cfg.actor.action_scale,
        device=args.device,
    )
    state_stdizer = StateStandardizer.from_dataset_stats(dataset_stats[STATE_KEY], device=args.device)
    rl_agent = ActorInferenceAgent(
        obs_shape=(3, *IMAGE_SIZE),
        prop_shape=(state_dim,),
        action_dim=action_dim,
        rl_cameras=list(CAMERA_KEYS),
        cfg=agent_cfg,
        residual_actor=True,
    )
    rl_agent.load_actor_state_dict(actor_state)
    rl_agent.actor.set_mask_gripper_residual(agent_cfg.actor.mask_gripper_residual)
    rl_agent.eval()

    if args.mock:
        robot = MockRobot(action_dim=PIPER_ACTION_DIM)
        cams = {"main": MockCamera(640, 480, 80), "wrist": MockCamera(640, 480, 120)}
    else:
        robot = create_robot(cfg["robot"])
        cams = {k: create_camera(v) for k, v in cfg["cameras"].items()}

    limits = None
    if "joint_limits_min_deg" in cfg and "joint_limits_max_deg" in cfg:
        limits = (np.array(cfg["joint_limits_min_deg"]), np.array(cfg["joint_limits_max_deg"]))
    ws_bounds, watchdog_cfg = build_safety_from_config(cfg)
    reset_before_rl = bool(cfg.get("safety", {}).get("reset_before_rl_episode", True))

    real_env = RealRobotEnv(
        robot=robot,
        cameras=cams,
        control_freq=float(cfg["control_freq"]),
        max_step_delta_deg=cfg.get("max_step_delta_deg", 12.0),
        joint_limits_deg=limits,
        workspace_bounds=ws_bounds,
        watchdog_cfg=watchdog_cfg,
    )
    real_env.connect()
    wrapper = ResidualEnvWrapper(
        env=real_env,
        base_policy=base_policy,
        action_scaler=action_scaler,
        state_standardizer=state_stdizer,
        device=args.device,
        fp16_base=fp16_base,
    )

    max_steps = int(args.max_steps if args.max_steps is not None else cfg.get("max_episode_steps", 450))
    ckpt_dir_name = _sanitize_rl_ckpt_dir_name(args.rl_ckpt)
    video_dir = REPO_ROOT / "outputs" / task_name / "eval_videos" / "rl" / ckpt_dir_name
    ddim_actual = int(getattr(base_policy.diffusion, "num_inference_steps", eff_ddim or 0))
    fps = float(cfg.get("control_freq", 20.0))
    dt = real_env.dt

    keys = KeyListener()
    keys.start()

    print(f"\n[RL Eval] Loaded RL={rl_ckpt_path.name} + Base={bc_ckpt_path.name} (ddim={ddim_actual}, fp16={fp16_base})")
    print("IDLE Controls   : [c] start eval episode | [r] safe reset | [q] quit")
    print("RUNNING Controls: [s] success (+1) | [f] fail/stop (0) | [x] discard\n")

    if not args.mock:
        real_env.safe_reset(open_gripper_first=True, move_to_init=True, duration=4.0)

    total_trials = 0
    total_successes = 0
    try:
        while True:
            k = keys.poll()
            if k == "q":
                print("\n[RL Eval] Quit requested.")
                break
            if k == "r":
                print("[RL Eval] Safe reset...")
                real_env.safe_reset(open_gripper_first=True, move_to_init=not args.mock, duration=4.0)
                continue
            if k == "c":
                obs, info = wrapper.safe_reset(
                    open_gripper_first=True,
                    move_to_init=reset_before_rl,
                    duration=0.0 if args.mock else 4.0,
                )
                outcome = "timeout"
                frames: list[tuple[np.ndarray, np.ndarray]] = []
                res_ms_list: list[float] = []
                base_ms_list: list[float] = []
                steps = 0

                for _ in range(max_steps):
                    t0 = time.perf_counter()
                    t_res0 = time.perf_counter()
                    res_act = rl_agent.act(obs, eval_mode=True, stddev=0.0, cpu=True)
                    res_ms_list.append((time.perf_counter() - t_res0) * 1000.0)

                    res_cpu = res_act.detach().cpu().reshape(wrapper.action_dim)
                    combined = torch.clamp(wrapper._last_base_naction + res_cpu, -1.0, 1.0)
                    target_deg = wrapper.action_scaler.unscale(combined.to(wrapper.device)).cpu().numpy()
                    raw_next_obs, next_info = real_env.step(target_deg, obs_at=t0 + dt)

                    t_base0 = time.perf_counter()
                    next_base = wrapper._infer_base_naction(raw_next_obs)
                    base_ms_list.append((time.perf_counter() - t_base0) * 1000.0)
                    wrapper._last_base_naction = next_base
                    obs = wrapper._augment_obs(raw_next_obs, next_base)
                    steps += 1

                    if args.record_video:
                        rd = next_info.get("raw_display") or {}
                        if "main" in rd and "wrist" in rd:
                            frames.append((_resize_to_max_height(rd["main"]), _resize_to_max_height(rd["wrist"])))

                    healthy, reason = real_env.check_sensor_health()
                    if not healthy:
                        real_env.robot.emergency_stop()
                        print(f"[RL Eval] WATCHDOG STOP: {reason}", flush=True)
                        outcome = "discarded"
                        break

                    jk = keys.poll()
                    if jk == "s":
                        outcome = "success"
                        break
                    if jk == "f":
                        outcome = "failed"
                        break
                    if jk == "x":
                        outcome = "discarded"
                        break

                if outcome != "discarded" and steps > 0:
                    total_trials += 1
                    if outcome == "success":
                        total_successes += 1
                    if args.record_video and frames:
                        trial_idx = _next_trial_index(video_dir)
                        vid_path = video_dir / f"trial_{trial_idx:03d}_{outcome}_{steps}steps.mp4"
                        _save_side_by_side_video(
                            frames,
                            vid_path,
                            fps,
                            header_label=f"{rl_ckpt_path.name} | ddim={ddim_actual} | {outcome.upper()}",
                        )
                        print(f"[RL Eval] Saved video -> {vid_path}")

                sr = (total_successes / total_trials * 100.0) if total_trials > 0 else 0.0
                avg_res = sum(res_ms_list) / max(1, len(res_ms_list))
                avg_tot = (sum(res_ms_list) + sum(base_ms_list)) / max(1, len(res_ms_list))
                print(
                    f"<<< Eval trial #{total_trials}: outcome={outcome} steps={steps} | "
                    f"SR={total_successes}/{total_trials} ({sr:.1f}%) | avg={avg_tot:.1f}ms (res={avg_res:.1f}ms)"
                )
                if not args.mock:
                    real_env.safe_reset(open_gripper_first=True, move_to_init=True, duration=4.0)
                print("Ready for next eval episode. Press [c] (eval), [r] (reset), or [q] (quit).")
            else:
                time.sleep(0.03)
    except KeyboardInterrupt:
        print("\n[RL Eval] Interrupted — disconnecting safely...")
    finally:
        keys.stop()
        wrapper.close()


if __name__ == "__main__":
    main()
