from __future__ import annotations

import numpy as np
import torch

from cover_real.constants import IMAGE_SIZE, MAIN_CAM_KEY, PIPER_ACTION_DIM, STATE_KEY, WRIST_CAM_KEY
from cover_real.data import build_image_transforms
from cover_real.data.episode_dataset import EpisodeDataset, EpisodeRecorder
from cover_real.rl.normalization import ActionScaler, StateStandardizer


def test_action_scaler_roundtrip_and_clamping():
    action_min = torch.tensor([-10.0, 0.0, 5.0, -1.0, -1.0, -1.0, 0.0])
    action_max = torch.tensor([10.0, 20.0, 5.0, 1.0, 1.0, 1.0, 101.4])  # dim 2 has zero range -> safeguard
    scaler = ActionScaler(action_min, action_max, action_scale=0.1, min_range_per_dim=0.1)

    mid = torch.tensor([0.0, 10.0, 5.0, 0.0, 0.0, 0.0, 50.7])
    scaled_mid = scaler.scale(mid)
    assert torch.allclose(scaled_mid, torch.zeros_like(scaled_mid), atol=1e-5)

    recovered = scaler.unscale(scaled_mid)
    assert torch.allclose(recovered, mid, atol=1e-4)

    extreme = torch.full((PIPER_ACTION_DIM,), 1e4)
    assert torch.all(scaler.scale(extreme) <= 1.0)
    assert torch.all(scaler.unscale(torch.full((PIPER_ACTION_DIM,), 5.0)) <= scaler.limits.max + 1e-5)


def test_state_standardizer_safeguard():
    mean = torch.zeros(PIPER_ACTION_DIM)
    std = torch.tensor([1.0, 0.0, 2.0, 0.001, 4.0, 5.0, 10.0])
    standardizer = StateStandardizer(mean, std, min_std=0.1)
    out = standardizer.standardize(torch.ones(PIPER_ACTION_DIM))
    assert torch.isfinite(out).all()
    assert torch.isclose(out[1], torch.tensor(10.0))


def test_episode_recorder_dataset_windowing_discard_and_delete_last(tmp_path):
    rec = EpisodeRecorder(tmp_path, robot_type="piper", fps=30, state_dim=PIPER_ACTION_DIM, action_dim=PIPER_ACTION_DIM)
    assert rec.delete_last_episode() is None

    # Record episode 0 (length 5)
    for t in range(5):
        rec.add_step(
            state=np.full(PIPER_ACTION_DIM, float(t), dtype=np.float32),
            main_img=np.full((3, *IMAGE_SIZE), t * 10, dtype=np.uint8),
            wrist_img=np.full((3, *IMAGE_SIZE), t * 20, dtype=np.uint8),
            action=np.full(PIPER_ACTION_DIM, float(t + 0.5), dtype=np.float32),
        )
    assert rec.save_episode() == 0

    # Buffer steps then discard -> must NOT save
    rec.add_step(
        state=np.zeros(PIPER_ACTION_DIM, dtype=np.float32),
        main_img=np.zeros((3, *IMAGE_SIZE), dtype=np.uint8),
        wrist_img=np.zeros((3, *IMAGE_SIZE), dtype=np.uint8),
        action=np.zeros(PIPER_ACTION_DIM, dtype=np.float32),
    )
    rec.discard_episode()

    # Record episode 1 (length 4)
    for t in range(4):
        rec.add_step(
            state=np.full(PIPER_ACTION_DIM, float(10 + t), dtype=np.float32),
            main_img=np.full((3, *IMAGE_SIZE), 100 + t, dtype=np.uint8),
            wrist_img=np.full((3, *IMAGE_SIZE), 150 + t, dtype=np.uint8),
            action=np.full(PIPER_ACTION_DIM, float(10 + t + 0.5), dtype=np.float32),
        )
    assert rec.save_episode() == 1

    ds = EpisodeDataset(tmp_path, n_obs_steps=2, action_horizon=4)
    assert ds.num_episodes == 2
    assert len(ds) == 9
    assert ds.state_dim == PIPER_ACTION_DIM
    assert ds.action_dim == PIPER_ACTION_DIM

    s0 = ds[0]
    assert s0[STATE_KEY].shape == (2, PIPER_ACTION_DIM)
    assert torch.allclose(s0[STATE_KEY][0], s0[STATE_KEY][1])
    assert s0[MAIN_CAM_KEY].shape == (2, 3, 128, 128)
    assert s0[WRIST_CAM_KEY].shape == (2, 3, 128, 128)
    assert s0["action"].shape == (4, PIPER_ACTION_DIM)
    assert s0["action_is_pad"].tolist() == [True, False, False, False]
    assert ds[1]["action_is_pad"].tolist() == [False, False, False, False]

    s4 = ds[4]
    assert torch.allclose(s4[STATE_KEY][:, 0], torch.tensor([3.0, 4.0]))
    assert s4["action_is_pad"].tolist() == [False, False, True, True]

    # Episode boundary isolation
    s5 = ds[5]
    assert torch.allclose(s5[STATE_KEY][:, 0], torch.tensor([10.0, 10.0]))

    # Delete last episode -> rebuilds meta.json with 1 episode remaining
    assert rec.delete_last_episode() == 1
    assert rec.num_saved_episodes == 1
    ds_after = EpisodeDataset(tmp_path)
    assert ds_after.num_episodes == 1
    assert len(ds_after) == 5

    # Delete remaining episode -> clears meta.json too
    assert rec.delete_last_episode() == 0
    assert rec.num_saved_episodes == 0
    assert not (tmp_path / "meta.json").exists()


def test_bc_image_transforms_and_episode_dataset_integration(tmp_path):
    assert build_image_transforms(None) is None
    assert build_image_transforms({"enable": False}) is None

    tf = build_image_transforms(
        {
            "enable": True,
            "max_num_transforms": 3,
            "random_order": False,
            "brightness": [0.8, 1.2],
            "contrast": [0.8, 1.2],
            "saturation": [0.5, 1.5],
            "hue": [-0.05, 0.05],
            "sharpness": [0.5, 1.5],
        }
    )
    assert tf is not None

    torch.manual_seed(0)
    base_img = torch.linspace(0.05, 0.95, 2 * 3 * 128 * 128, dtype=torch.float32).reshape(2, 3, 128, 128)
    aug = tf(base_img.clone())
    assert aug.shape == base_img.shape
    assert aug.dtype == torch.float32
    assert float(aug.min()) >= 0.0 and float(aug.max()) <= 1.0
    assert not torch.allclose(aug, base_img, atol=1e-4)

    rec = EpisodeRecorder(tmp_path, robot_type="piper", fps=20.0, state_dim=PIPER_ACTION_DIM, action_dim=PIPER_ACTION_DIM)
    rng = np.random.default_rng(42)
    for t in range(4):
        rec.add_step(
            state=np.full(PIPER_ACTION_DIM, float(t), dtype=np.float32),
            main_img=rng.integers(20, 230, size=(3, *IMAGE_SIZE), dtype=np.uint8),
            wrist_img=rng.integers(20, 230, size=(3, *IMAGE_SIZE), dtype=np.uint8),
            action=np.full(PIPER_ACTION_DIM, float(t + 1), dtype=np.float32),
        )
    rec.save_episode()

    ds = EpisodeDataset(tmp_path, n_obs_steps=2, action_horizon=4, image_transforms=tf)
    sample = ds[2]
    assert sample[MAIN_CAM_KEY].shape == (2, 3, 128, 128)
    assert sample[WRIST_CAM_KEY].shape == (2, 3, 128, 128)
    assert float(sample[MAIN_CAM_KEY].min()) >= 0.0 and float(sample[MAIN_CAM_KEY].max()) <= 1.0
    assert float(sample[WRIST_CAM_KEY].min()) >= 0.0 and float(sample[WRIST_CAM_KEY].max()) <= 1.0
