from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from cover_real.config_loader import load_yaml_config
from cover_real.constants import IMAGE_SIZE, PIPER_ACTION_DIM, STATE_KEY
from cover_real.data.episode_dataset import EpisodeDataset, EpisodeRecorder
from cover_real.lane import LaNERewardShaper, resolve_e2c_weights_dir
from cover_real.policies import DiffusionConfig, DiffusionPolicy, save_policy
from cover_real.rl.config import ActorConfig, CriticConfig, QAgentConfig, RLAlgoConfig, VitEncoderConfig
from cover_real.runtime.ipc import EpisodeServer
from cover_real.runtime.learner_engine import LearnerEngine
from cover_real.runtime.wandb_utils import (
    DEFAULT_WANDB_PROJECTS,
    init_wandb_run,
    make_wandb_histogram,
    resolve_wandb_settings,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, mod_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(mod_name, str(REPO_ROOT / rel_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_fake_wandb(*, fail_online_once: bool = False):
    calls: dict = {
        "init": [],
        "runs": [],
        "log": [],
        "define_metric": [],
        "histograms": [],
        "finished": 0,
    }

    class _FakeHistogram:
        def __init__(self, data):
            self.data = np.asarray(data)
            calls["histograms"].append(self.data)

    class _FakeRun:
        def __init__(self, mode: str, project: str):
            self.url = None if mode == "offline" else f"https://wandb.test/{project}/run-1"
            self.summary: dict = {}

        def finish(self):
            calls["finished"] += 1

    fake = SimpleNamespace()
    fake.Histogram = _FakeHistogram
    online_attempts = 0

    def _init(**kwargs):
        nonlocal online_attempts
        calls["init"].append(dict(kwargs))
        calls["env_at_init"] = {k: v for k, v in os.environ.items() if k.startswith("WANDB_")}
        if fail_online_once and kwargs.get("mode") == "online" and online_attempts == 0:
            online_attempts += 1
            raise RuntimeError("simulated auth/network failure")
        run = _FakeRun(kwargs.get("mode", "online"), kwargs.get("project", ""))
        calls["runs"].append(run)
        return run

    def _log(data, step=None):
        calls["log"].append((dict(data), step))

    def _define_metric(name, step_metric=None):
        calls["define_metric"].append((name, step_metric))

    def _finish():
        calls["finished"] += 1

    fake.init = _init
    fake.log = _log
    fake.define_metric = _define_metric
    fake.finish = _finish
    return fake, calls


def _mock_dino_embed(main_u8: torch.Tensor, wrist_u8: torch.Tensor) -> torch.Tensor:
    b = main_u8.shape[0]
    m = main_u8.float().mean(dim=(1, 2, 3)).unsqueeze(-1) / 255.0
    w = wrist_u8.float().mean(dim=(1, 2, 3)).unsqueeze(-1) / 255.0
    basis = torch.linspace(0.1, 1.0, 384, device=main_u8.device).unsqueeze(0)
    return torch.cat([m * basis, w * basis], dim=1).reshape(b, 768)


def _create_tiny_dataset(ds_dir: Path, *, num_episodes: int = 2, ep_len: int = 5) -> None:
    rec = EpisodeRecorder(ds_dir, robot_type="piper", fps=20.0, state_dim=PIPER_ACTION_DIM, action_dim=PIPER_ACTION_DIM)
    for ep in range(num_episodes):
        for t in range(ep_len):
            rec.add_step(
                state=np.full(PIPER_ACTION_DIM, float(t + ep), dtype=np.float32),
                main_img=np.full((3, *IMAGE_SIZE), 40 + t * 10, dtype=np.uint8),
                wrist_img=np.full((3, *IMAGE_SIZE), 80 + t * 10, dtype=np.uint8),
                action=np.full(PIPER_ACTION_DIM, float(t + 0.5), dtype=np.float32),
            )
        rec.save_episode()


def test_wandb_project_defaults_overrides_and_offline_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    assert DEFAULT_WANDB_PROJECTS == {
        "e2c": "real_rl_e2c",
        "base": "real_rl_base",
        "residual": "real_rl_residual",
    }

    pnp_cfg = load_yaml_config(REPO_ROOT / "configs" / "piper_pick_and_place.yaml")
    pico_cfg = load_yaml_config(REPO_ROOT / "configs" / "piper_pico_vr.yaml")
    sim_cfg = load_yaml_config(REPO_ROOT / "configs" / "piper_box_cube_sim.yaml")

    for cfg in (pnp_cfg, pico_cfg, {}):
        assert resolve_wandb_settings(cfg, "e2c")["project"] == "real_rl_e2c"
        assert resolve_wandb_settings(cfg, "base")["project"] == "real_rl_base"
        assert resolve_wandb_settings(cfg, "residual")["project"] == "real_rl_residual"
        assert resolve_wandb_settings(cfg, "e2c")["enabled"] is True

    # YAML project overrides and CLI overrides
    custom_cfg = {"wandb": {"enable": True, "e2c_project": "custom_e2c", "entity": "my_team"}}
    s_yaml = resolve_wandb_settings(custom_cfg, "e2c")
    assert s_yaml["project"] == "custom_e2c" and s_yaml["entity"] == "my_team"
    s_cli = resolve_wandb_settings(custom_cfg, "e2c", project="cli_e2c", name="run_x", mode="offline")
    assert s_cli["project"] == "cli_e2c" and s_cli["name"] == "run_x" and s_cli["mode"] == "offline"

    # Disabled sources: --no-wandb, WANDB_MODE=disabled, sim yaml enable=false
    assert resolve_wandb_settings(pnp_cfg, "base", disabled=True)["enabled"] is False
    assert resolve_wandb_settings(sim_cfg, "residual")["enabled"] is False
    monkeypatch.setenv("WANDB_MODE", "disabled")
    assert resolve_wandb_settings(pnp_cfg, "e2c")["enabled"] is False
    monkeypatch.delenv("WANDB_MODE", raising=False)

    # No WANDB_API_KEY and no ~/.netrc (plus empty WANDB_* env vars from Docker Compose) -> stripped & offline fallback
    monkeypatch.setenv("WANDB_MODE", "")
    monkeypatch.setenv("WANDB_ENTITY", "")
    monkeypatch.setenv("WANDB_API_KEY", "")
    fake_wb, calls = _make_fake_wandb()
    monkeypatch.setitem(sys.modules, "wandb", fake_wb)
    orig_cfg = dict(pnp_cfg)
    wb, run = init_wandb_run(
        cfg=orig_cfg,
        stage="e2c",
        run_dir=tmp_path / "run_e2c",
        extra_config={"foo": 1},
        default_name="test_run",
    )
    assert wb is fake_wb and run is not None
    assert "run_meta" not in orig_cfg
    assert "WANDB_MODE" not in calls["env_at_init"]
    assert "WANDB_ENTITY" not in calls["env_at_init"]
    assert "WANDB_API_KEY" not in calls["env_at_init"]
    assert calls["init"][-1]["project"] == "real_rl_e2c"
    assert calls["init"][-1]["mode"] == "offline"
    assert calls["init"][-1]["config"]["run_meta"]["foo"] == 1

    # Online failure automatically retries in offline mode
    monkeypatch.setenv("WANDB_API_KEY", "dummy_test_key")
    fake_wb_retry, retry_calls = _make_fake_wandb(fail_online_once=True)
    monkeypatch.setitem(sys.modules, "wandb", fake_wb_retry)
    wb2, run2 = init_wandb_run(cfg=pnp_cfg, stage="residual", run_dir=tmp_path / "run_rl")
    assert wb2 is fake_wb_retry and run2 is not None
    assert [c["mode"] for c in retry_calls["init"]] == ["online", "offline"]
    assert retry_calls["init"][-1]["project"] == "real_rl_residual"


def test_residual_rl_metrics_and_wandb_formatting_pipeline(tmp_path: Path):
    ds_dir = tmp_path / "data" / "pick_place_test"
    _create_tiny_dataset(ds_dir, num_episodes=2, ep_len=5)
    ds = EpisodeDataset(ds_dir, n_obs_steps=2, action_horizon=8)
    bc_cfg = DiffusionConfig(
        state_dim=PIPER_ACTION_DIM,
        action_dim=PIPER_ACTION_DIM,
        n_obs_steps=2,
        horizon=8,
        n_action_steps=4,
        down_dims=(32, 64),
        diffusion_step_embed_dim=32,
        spatial_softmax_num_keypoints=8,
        num_train_timesteps=10,
        num_inference_steps=2,
        noise_scheduler_type="DDIM",
        pretrained_backbone_weights=None,
    )
    bc_ckpt = tmp_path / "checkpoints" / "pick_place_test" / "base" / "bc_policy.pt"
    save_policy(DiffusionPolicy(bc_cfg, ds.stats), bc_ckpt)

    ep_srv = EpisodeServer(host="127.0.0.1", port=0, broadcast_port=0)
    agent_cfg = QAgentConfig(
        device="cpu",
        vit=VitEncoderConfig(depth=1, embed_dim=32, num_heads=4),
        critic=CriticConfig(hidden_dim=64, spatial_emb=64, num_q=4, num_layers=1),
        actor=ActorConfig(feature_dim=32, hidden_dim=64, num_layers=1, action_scale=0.1),
    )
    algo_cfg = RLAlgoConfig(
        batch_size=4,
        learning_starts=4,
        critic_warmup_steps=1,
        actor_update_cadence=1,
        target_utd=2.0,
        moving_avg_window=4,
    )
    learner = LearnerEngine(
        dataset_dir=ds_dir,
        bc_ckpt_path=bc_ckpt,
        agent_cfg=agent_cfg,
        algo_cfg=algo_cfg,
        server=ep_srv,
        work_dir=tmp_path / "outputs" / "pick_place_test",
        embed_fn=_mock_dino_embed,
    )
    try:
        # Ingest 1 online warmup_pure episode and 1 eval episode
        L = 5
        tr = {
            "states": np.zeros((L + 1, PIPER_ACTION_DIM), dtype=np.float32),
            "base_actions": np.zeros((L + 1, PIPER_ACTION_DIM), dtype=np.float32),
            "frames_main_u8": np.full((L + 1, 3, *IMAGE_SIZE), 60, dtype=np.uint8),
            "frames_wrist_u8": np.full((L + 1, 3, *IMAGE_SIZE), 90, dtype=np.uint8),
            "action": np.zeros((L, PIPER_ACTION_DIM), dtype=np.float32),
            "done": np.array([False, False, False, False, True]),
            "reward": np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        }
        learner._ingest_episode({"transitions": tr, "success": True, "outcome": "success", "mode": "warmup_pure"})
        learner._record_episode_outcome(mode="eval", outcome="success", success=True, steps=4)

        ep_logs = learner.pop_pending_episode_logs()
        assert len(ep_logs) == 2
        assert learner.pop_pending_episode_logs() == []

        mod_learner = _load_script_module("scripts/4_run_learner.py", "cover_real_test_4_run_learner")
        ep_train_wb = mod_learner._format_episode_wandb_log(ep_logs[0])
        assert ep_train_wb["episode/index"] == 1
        assert ep_train_wb["episode/is_warmup"] == 1.0
        assert ep_train_wb["episode/is_base_eval"] == 1.0
        assert "eval/success_rate" not in ep_train_wb

        ep_eval_wb = mod_learner._format_episode_wandb_log(ep_logs[1])
        assert ep_eval_wb["episode/is_eval"] == 1.0
        assert ep_eval_wb["eval/success_rate"] == pytest.approx(1.0)
        assert ep_eval_wb["eval/episodes"] == 1

        metrics = learner.step_training()
        assert metrics is not None

        for expected_key in (
            "train/actor_loss_base",
            "train/actor_loss_total",
            "train/residual_l1_magnitude",
            "train/residual_l2_magnitude",
            "data/terminal_share",
            "lane/PBRS_dense_min",
            "lane/PBRS_dense_max",
            "lane/min_dist_main_next_avg",
            "lane/rem_t_weighted_next",
            "buffer/online_size",
            "buffer/offline_size",
            "training/actor_lr",
            "training/stddev",
            "training/grad_steps",
            "timing/batch_sample_ms",
            "timing/lane_shape_ms",
            "timing/grad_update_ms",
            "learner/eval_sr",
        ):
            assert expected_key in metrics, f"Missing expected RL metric {expected_key!r}"

        # Status dict must remain JSON-serializable (no arrays or tensors leaked into _latest_metrics)
        serialized = json.dumps(learner.get_status_dict())
        assert "train/actor_loss_base" in serialized

        fake_wb, wb_calls = _make_fake_wandb()
        train_wb = mod_learner._format_train_wandb_log(
            fake_wb,
            metrics,
            elapsed_s=2.0,
            grad_steps_delta=1,
            reward_type=algo_cfg.reward_type,
        )
        assert not any(k.startswith("_") for k in train_wb)
        assert train_wb["training/SPS"] == pytest.approx(0.5)
        for hist_key in (
            "histograms/residual_actions",
            "histograms/critic_qt",
            "lane/Phi_next_hist",
            "lane/PBRS_dense_hist",
            "lane/S_main_next_hist",
            "lane/S_wrist_next_hist",
        ):
            assert hist_key in train_wb, f"Missing histogram {hist_key!r}"
        assert make_wandb_histogram(fake_wb, torch.tensor([float("nan")])) is None
        assert len(wb_calls["histograms"]) == 6

        # Also check unified mode shape_reward metrics & histogram arrays
        shaper_u = LaNERewardShaper(
            device=torch.device("cpu"),
            action_dim=PIPER_ACTION_DIM,
            offline_rb=learner.offline_rb,
            p_reward=0.1,
            reward_type="reward_pbrs_unified_no_mask_nstep",
            e2c_mode="unified",
            z_dim=8,
            embed_fn=_mock_dino_embed,
        )
        shaper_u.precompute_buffer_dino(learner.offline_rb)
        e2c_upd = shaper_u.update_e2c(num_updates=2, batch_size=4, mse_tol=None)
        assert e2c_upd["lane/e2c_updates"] == pytest.approx(2.0)
        shaper_u.initialize_demos()
        u_stats = shaper_u.shape_reward(learner.offline_rb.sample(4))
        for k in (
            "lane/Phi_curr_avg",
            "lane/PBRS_dense_min",
            "lane/PBRS_dense_max",
            "lane/min_dist_unified_next_avg",
            "lane/rem_t_unified_next_avg",
            "lane/ref_one_step_dist_unified",
            "_lane_S_unified_next",
        ):
            assert k in u_stats
    finally:
        ep_srv.stop()


def test_e2c_and_bc_scripts_log_to_default_wandb_projects(tmp_path: Path, monkeypatch):
    ds_dir = tmp_path / "data" / "tiny_task"
    _create_tiny_dataset(ds_dir, num_episodes=2, ep_len=4)

    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    # 1) 3_train_e2c.py -> project real_rl_e2c
    fake_wb_e2c, e2c_calls = _make_fake_wandb()
    monkeypatch.setitem(sys.modules, "wandb", fake_wb_e2c)
    mod_e2c = _load_script_module("scripts/3_train_e2c.py", "cover_real_test_3_train_e2c")

    class _FakeDino(torch.nn.Module):
        def forward(self, x):
            return torch.ones((x.shape[0], 384), dtype=torch.float32, device=x.device)

    monkeypatch.setattr(mod_e2c, "load_dinov2", lambda device: _FakeDino().to(device))
    e2c_save_dir = tmp_path / "checkpoints" / "tiny_task" / "e2c"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "3_train_e2c.py",
            "--config",
            str(REPO_ROOT / "configs" / "piper_pick_and_place.yaml"),
            "--dataset-dir",
            str(ds_dir),
            "--save-dir",
            str(e2c_save_dir),
            "--mode",
            "decoupled",
            "--z-dim",
            "8",
            "--epochs",
            "2",
            "--save-freq",
            "1",
            "--device",
            "cpu",
        ],
    )
    mod_e2c.main()

    assert e2c_calls["init"][0]["project"] == "real_rl_e2c"
    assert e2c_calls["init"][0]["mode"] == "offline"
    assert len(e2c_calls["log"]) == 2
    first_e2c_log, first_e2c_step = e2c_calls["log"][0]
    assert first_e2c_step == 1
    for k in ("e2c/loss_m", "e2c/loss_w", "e2c/mse_avg", "e2c/epoch", "e2c/global_step", "time/epoch_s"):
        assert k in first_e2c_log
    assert e2c_calls["finished"] >= 1
    ts_dirs = [p for p in e2c_save_dir.iterdir() if p.is_dir() and re.fullmatch(r"\d{14}", p.name)]
    assert len(ts_dirs) == 1
    run_dir = ts_dirs[0]
    assert resolve_e2c_weights_dir(e2c_save_dir, mode="decoupled") == run_dir
    for fname in (
        "e2c_main.pt",
        "e2c_wrist.pt",
        "e2c_main_epoch_0001.pt",
        "e2c_wrist_epoch_0001.pt",
        "e2c_main_epoch_0002.pt",
        "e2c_wrist_epoch_0002.pt",
    ):
        assert (run_dir / fname).exists()

    # 2) 2_train_bc.py -> project real_rl_base
    fake_wb_bc, bc_calls = _make_fake_wandb()
    monkeypatch.setitem(sys.modules, "wandb", fake_wb_bc)
    mod_bc = _load_script_module("scripts/2_train_bc.py", "cover_real_test_2_train_bc")

    pnp_bc_cfg = load_yaml_config(REPO_ROOT / "configs" / "piper_pick_and_place.yaml")
    pnp_bc_cfg["bc"] = dict(pnp_bc_cfg["bc"], horizon=8, n_action_steps=4, num_workers=0)
    monkeypatch.setattr(mod_bc, "load_yaml_config", lambda _path: pnp_bc_cfg)

    def _tiny_diffusion_config(**kwargs):
        kwargs["down_dims"] = (32, 64)
        kwargs["diffusion_step_embed_dim"] = 32
        kwargs["spatial_softmax_num_keypoints"] = 8
        kwargs["num_train_timesteps"] = 10
        kwargs["pretrained_backbone_weights"] = None
        return DiffusionConfig(**kwargs)

    monkeypatch.setattr(mod_bc, "DiffusionConfig", _tiny_diffusion_config)
    bc_out = tmp_path / "checkpoints" / "tiny_task" / "base" / "bc_policy.pt"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "2_train_bc.py",
            "--config",
            str(REPO_ROOT / "configs" / "piper_pick_and_place.yaml"),
            "--dataset-dir",
            str(ds_dir),
            "--output",
            str(bc_out),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--log-freq",
            "1",
            "--no-image-transforms",
            "--device",
            "cpu",
        ],
    )
    mod_bc.main()

    assert bc_calls["init"][0]["project"] == "real_rl_base"
    assert bc_calls["init"][0]["mode"] == "offline"
    assert len(bc_calls["log"]) == 2
    first_bc_log, first_bc_step = bc_calls["log"][0]
    assert first_bc_step == 1
    for k in (
        "train/loss",
        "train/loss_avg",
        "train/grad_norm",
        "train/lr",
        "train/samples",
        "time/data_load_ms",
        "time/update_ms",
        "time/iter_ms",
    ):
        assert k in first_bc_log
    assert bc_calls["finished"] >= 1
    assert bc_out.exists()


def test_e2c_interrupt_saves_checkpoint_and_loader_resolves_latest_timestamp_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds_dir = tmp_path / "data" / "interrupt_task"
    _create_tiny_dataset(ds_dir, num_episodes=2, ep_len=4)

    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    fake_wb, wb_calls = _make_fake_wandb()
    monkeypatch.setitem(sys.modules, "wandb", fake_wb)
    mod_e2c = _load_script_module("scripts/3_train_e2c.py", "cover_real_test_3_train_e2c_interrupt")

    class _InterruptingDino(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            if self.calls >= 5:
                raise KeyboardInterrupt("simulated stop")
            return torch.ones((x.shape[0], 384), dtype=torch.float32, device=x.device)

    monkeypatch.setattr(mod_e2c, "load_dinov2", lambda device: _InterruptingDino().to(device))
    base_e2c_dir = tmp_path / "checkpoints" / "interrupt_task" / "e2c"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "3_train_e2c.py",
            "--config",
            str(REPO_ROOT / "configs" / "piper_pick_and_place.yaml"),
            "--dataset-dir",
            str(ds_dir),
            "--save-dir",
            str(base_e2c_dir),
            "--mode",
            "decoupled",
            "--z-dim",
            "8",
            "--epochs",
            "5",
            "--save-freq",
            "100",
            "--device",
            "cpu",
        ],
    )
    mod_e2c.main()

    assert wb_calls["finished"] >= 1
    assert wb_calls["runs"][0].summary["e2c/interrupted"] is True
    ts_dirs = [p for p in base_e2c_dir.iterdir() if p.is_dir() and re.fullmatch(r"\d{14}", p.name)]
    assert len(ts_dirs) == 1
    interrupted_dir = ts_dirs[0]
    assert (interrupted_dir / "e2c_main.pt").exists()
    assert (interrupted_dir / "e2c_wrist.pt").exists()
    assert (interrupted_dir / "e2c_main_interrupted_epoch_0002.pt").exists()
    assert (interrupted_dir / "e2c_wrist_interrupted_epoch_0002.pt").exists()

    # Empty newer timestamp folder (e.g. aborted before first step) must be skipped in favor of valid run dir
    (base_e2c_dir / "20990101000000" / "wandb").mkdir(parents=True, exist_ok=True)
    assert resolve_e2c_weights_dir(base_e2c_dir, mode="decoupled") == interrupted_dir

    # Newer completed timestamp dir wins over older valid timestamp dir
    newer_valid_dir = base_e2c_dir / "20980101000000"
    newer_valid_dir.mkdir(parents=True, exist_ok=True)
    torch.save(torch.load(interrupted_dir / "e2c_main.pt", map_location="cpu", weights_only=True), newer_valid_dir / "e2c_main.pt")
    torch.save(torch.load(interrupted_dir / "e2c_wrist.pt", map_location="cpu", weights_only=True), newer_valid_dir / "e2c_wrist.pt")
    assert resolve_e2c_weights_dir(base_e2c_dir, mode="decoupled") == newer_valid_dir

    assert resolve_e2c_weights_dir(tmp_path / "missing") is None

    shaper = LaNERewardShaper(
        device="cpu",
        action_dim=PIPER_ACTION_DIM,
        offline_rb={("next", "done"): torch.tensor([True, True])},
        e2c_mode="decoupled",
        z_dim=8,
        embed_fn=_mock_dino_embed,
    )
    loaded_dir = shaper.load_pretrained_e2c(base_e2c_dir)
    assert loaded_dir == newer_valid_dir


def test_bc_resume_with_optimizer_state_warm_start_and_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds_dir = tmp_path / "data" / "bc_resume_task"
    _create_tiny_dataset(ds_dir, num_episodes=2, ep_len=5)

    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    fake_wb, _ = _make_fake_wandb()
    monkeypatch.setitem(sys.modules, "wandb", fake_wb)
    mod_bc = _load_script_module("scripts/2_train_bc.py", "cover_real_test_2_train_bc_resume")

    pnp_bc_cfg = load_yaml_config(REPO_ROOT / "configs" / "piper_pick_and_place.yaml")
    pnp_bc_cfg["bc"] = dict(pnp_bc_cfg["bc"], horizon=8, n_action_steps=4, num_workers=0)
    monkeypatch.setattr(mod_bc, "load_yaml_config", lambda _path: pnp_bc_cfg)

    def _tiny_diffusion_config(**kwargs):
        kwargs["down_dims"] = (32, 64)
        kwargs["diffusion_step_embed_dim"] = 32
        kwargs["spatial_softmax_num_keypoints"] = 8
        kwargs["num_train_timesteps"] = 10
        kwargs["pretrained_backbone_weights"] = None
        return DiffusionConfig(**kwargs)

    monkeypatch.setattr(mod_bc, "DiffusionConfig", _tiny_diffusion_config)

    bc_out = tmp_path / "checkpoints" / "bc_resume_task" / "base" / "bc_policy.pt"
    train_state_file = bc_out.with_name("bc_policy_train_state.pt")

    # 1) Initial 2-step run -> writes bc_policy.pt + bc_policy_train_state.pt (step=2)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "2_train_bc.py",
            "--config",
            str(REPO_ROOT / "configs" / "piper_pick_and_place.yaml"),
            "--dataset-dir",
            str(ds_dir),
            "--output",
            str(bc_out),
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--save-freq",
            "2",
            "--log-freq",
            "1",
            "--no-image-transforms",
            "--no-wandb",
            "--device",
            "cpu",
        ],
    )
    mod_bc.main()
    assert bc_out.is_file()
    assert bc_out.with_name("bc_policy_step_2.pt").is_file()
    assert train_state_file.is_file()
    ts1 = torch.load(train_state_file, map_location="cpu", weights_only=False)
    assert ts1["step"] == 2
    assert len(ts1["optimizer_state_dict"]["state"]) > 0

    # 2) Auto-resume (--resume) to step 4 -> restores optimizer & continues from step 3..4
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "2_train_bc.py",
            "--config",
            str(REPO_ROOT / "configs" / "piper_pick_and_place.yaml"),
            "--dataset-dir",
            str(ds_dir),
            "--output",
            str(bc_out),
            "--resume",
            "--steps",
            "4",
            "--batch-size",
            "2",
            "--save-freq",
            "2",
            "--log-freq",
            "1",
            "--no-image-transforms",
            "--no-wandb",
            "--device",
            "cpu",
        ],
    )
    mod_bc.main()
    ts2 = torch.load(train_state_file, map_location="cpu", weights_only=False)
    assert ts2["step"] == 4
    assert bc_out.with_name("bc_policy_step_4.pt").is_file()

    # 3) Legacy warm-start (without train_state.pt) from bc_policy_step_4.pt + interrupt at step 5
    train_state_file.unlink()
    orig_compute_loss = DiffusionPolicy.compute_loss
    call_counter = {"n": 0}

    def _interrupt_on_second_call(self, batch):
        call_counter["n"] += 1
        if call_counter["n"] >= 2:
            raise KeyboardInterrupt("simulated ctrl-c")
        return orig_compute_loss(self, batch)

    monkeypatch.setattr(DiffusionPolicy, "compute_loss", _interrupt_on_second_call)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "2_train_bc.py",
            "--config",
            str(REPO_ROOT / "configs" / "piper_pick_and_place.yaml"),
            "--dataset-dir",
            str(ds_dir),
            "--output",
            str(bc_out),
            "--resume",
            str(bc_out.with_name("bc_policy_step_4.pt")),
            "--steps",
            "8",
            "--batch-size",
            "2",
            "--save-freq",
            "10",
            "--log-freq",
            "1",
            "--no-image-transforms",
            "--no-wandb",
            "--device",
            "cpu",
        ],
    )
    mod_bc.main()
    assert bc_out.with_name("bc_policy_interrupted_step_5.pt").is_file()
    ts3 = torch.load(train_state_file, map_location="cpu", weights_only=False)
    assert ts3["step"] == 5
