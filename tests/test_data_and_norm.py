from __future__ import annotations

import numpy as np
import pytest
import torch

from cover_real.constants import IMAGE_SIZE, MAIN_CAM_KEY, STATE_KEY, WRIST_CAM_KEY
from cover_real.data.episode_dataset import EpisodeDataset, EpisodeRecorder
from cover_real.rl.normalization import ActionScaler, StateStandardizer


def test_action_scaler_roundtrip_and_clamping():
    action_min = torch.tensor([-10.0, 0.0, 5.0, -1.0, -1.0, -1.0, 0.0])
    action_max = torch.tensor([10.0, 20.0, 5.0, 1.0, 1.0, 1.0, 70.0])  # dim 2 has zero range -> safeguard
    scaler = ActionScaler(action_min, action_max, action_scale=0.1, min_range_per_dim=0.1)

    mid = torch.tensor([0.0, 10.0, 5.0, 0.0, 0.0, 0.0, 35.0])
    scaled_mid = scaler.scale(mid)
    assert torch.allclose(scaled_mid, torch.zeros_like(scaled_mid), atol=1e-5)

    recovered = scaler.unscale(scaled_mid)
    assert torch.allclose(recovered, mid, atol=1e-4)

    extreme = torch.full((7,), 1e4)
    assert torch.all(scaler.scale(extreme) <= 1.0)
    assert torch.all(scaler.unscale(torch.full((7,), 5.0)) <= scaler.limits.max + 1e-5)


def test_state_standardizer_safeguard():
    mean = torch.zeros(8)
    std = torch.tensor([1.0, 0.0, 2.0, 0.001, 4.0, 5.0, 6.0, 10.0])
    standardizer = StateStandardizer(mean, std, min_std=0.1)
    out = standardizer.standardize(torch.ones(8))
    assert torch.isfinite(out).all()
    assert torch.isclose(out[1], torch.tensor(10.0))  # 1.0 / 0.1


def test_episode_recorder_and_dataset_windowing_and_discard(tmp_path):
    rec = EpisodeRecorder(tmp_path, robot_type="nero", fps=20, state_dim=8, action_dim=8)

    # Record episode 0 (length 5)
    for t in range(5):
        state = np.full(8, float(t), dtype=np.float32)
        act = np.full(8, float(t + 0.5), dtype=np.float32)
        main_img = np.full((3, *IMAGE_SIZE), t * 10, dtype=np.uint8)
        wrist_img = np.full((3, *IMAGE_SIZE), t * 20, dtype=np.uint8)
        rec.add_step(state=state, main_img=main_img, wrist_img=wrist_img, action=act)
    ep0_idx = rec.save_episode()
    assert ep0_idx == 0

    # Buffer steps then discard -> must NOT save
    rec.add_step(
        state=np.zeros(8, dtype=np.float32),
        main_img=np.zeros((3, *IMAGE_SIZE), dtype=np.uint8),
        wrist_img=np.zeros((3, *IMAGE_SIZE), dtype=np.uint8),
        action=np.zeros(8, dtype=np.float32),
    )
    rec.discard_episode()

    # Record episode 1 (length 4)
    for t in range(4):
        state = np.full(8, float(10 + t), dtype=np.float32)
        act = np.full(8, float(10 + t + 0.5), dtype=np.float32)
        main_img = np.full((3, *IMAGE_SIZE), 100 + t, dtype=np.uint8)
        wrist_img = np.full((3, *IMAGE_SIZE), 150 + t, dtype=np.uint8)
        rec.add_step(state=state, main_img=main_img, wrist_img=wrist_img, action=act)
    ep1_idx = rec.save_episode()
    assert ep1_idx == 1

    ds = EpisodeDataset(tmp_path, n_obs_steps=2, action_horizon=4)
    assert ds.num_episodes == 2
    assert len(ds) == 9
    assert ds.state_dim == 8
    assert ds.action_dim == 8

    # First frame of episode 0 (t=0): deltas [-1, 0, 1, 2] -> index 0 (t=-1) is left-padded; t=1 has no pad
    s0 = ds[0]
    assert s0[STATE_KEY].shape == (2, 8)
    assert torch.allclose(s0[STATE_KEY][0], s0[STATE_KEY][1])
    assert s0[MAIN_CAM_KEY].shape == (2, 3, 128, 128)
    assert s0[MAIN_CAM_KEY].dtype == torch.float32
    assert s0[WRIST_CAM_KEY].shape == (2, 3, 128, 128)
    assert s0["action"].shape == (4, 8)
    assert s0["action_is_pad"].tolist() == [True, False, False, False]
    assert ds[1]["action_is_pad"].tolist() == [False, False, False, False]

    # Last frame of episode 0 (index 4): t=4 with n_obs_steps=2 -> [3, 4], action horizon [3,4,4,4] with pad [F, F, T, T]
    s4 = ds[4]
    assert torch.allclose(s4[STATE_KEY][:, 0], torch.tensor([3.0, 4.0]))
    assert s4["action_is_pad"].tolist() == [False, False, True, True]

    # Check episode boundary isolation: first frame of episode 1 (index 5) must NOT bleed from episode 0!
    s5 = ds[5]
    assert torch.allclose(s5[STATE_KEY][:, 0], torch.tensor([10.0, 10.0]))

    # Check stats compatibility with ActionScaler & StateStandardizer
    scaler = ActionScaler.from_dataset_stats(ds.stats["action"], action_scale=0.1)
    stdizer = StateStandardizer.from_dataset_stats(ds.stats[STATE_KEY])
    assert scaler.scale(torch.zeros(8)).shape == (8,)
    assert stdizer.standardize(torch.zeros(8)).shape == (8,)
