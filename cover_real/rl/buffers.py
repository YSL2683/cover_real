from __future__ import annotations

from pathlib import Path

import torch
from tensordict import TensorDict
from torch import nn
from torchrl.data import LazyMemmapStorage, LazyTensorStorage, TensorDictReplayBuffer

from cover_real.constants import BASE_ACTION_KEY, MAIN_CAM_KEY, STATE_KEY, WRIST_CAM_KEY
from cover_real.data.episode_dataset import EpisodeDataset
from cover_real.rl.normalization import ActionScaler, StateStandardizer


def compute_episode_multistep(episode_td: TensorDict, n_steps: int = 3, gamma: float = 0.99) -> TensorDict:
    """Compute exact n-step returns on a complete 1D episode TensorDict [T] without cross-episode lag."""
    T = episode_td.shape[0]
    out = episode_td.clone()
    orig_rew = episode_td["next", "reward"].view(T)
    done = episode_td["next", "done"].view(T).bool()
    device = orig_rew.device

    summed_rew = torch.zeros(T, dtype=torch.float32, device=device)
    steps_taken = torch.zeros(T, dtype=torch.long, device=device)
    target_idx = torch.zeros(T, dtype=torch.long, device=device)
    nonterminal = torch.zeros(T, dtype=torch.bool, device=device)

    for t in range(T):
        acc = 0.0
        max_k = min(n_steps, T - t)
        end_k = max_k - 1
        hit_done = False
        for k in range(max_k):
            acc += (gamma**k) * float(orig_rew[t + k].item())
            if bool(done[t + k].item()):
                end_k = k
                hit_done = True
                break
        summed_rew[t] = acc
        steps_taken[t] = end_k + 1
        target_idx[t] = t + end_k
        nonterminal[t] = (end_k + 1 == n_steps) and (not hit_done)

    next_obs_gathered = episode_td["next", "obs"][target_idx]
    out.set(("next", "original_reward"), orig_rew)
    out.set(("next", "reward"), summed_rew)
    out.set(("next", "obs"), next_obs_gathered)
    out.set("steps_to_next_obs", steps_taken)
    out.set("gamma", gamma ** steps_taken.float())
    out.set("nonterminal", nonterminal)
    return out


def make_replay_buffer(
    max_size: int,
    batch_size: int | None = None,
    scratch_dir: str | Path | None = None,
) -> TensorDictReplayBuffer:
    del batch_size  # Explicit batch size is passed at .sample(n) call sites
    if scratch_dir is not None:
        Path(scratch_dir).mkdir(parents=True, exist_ok=True)
        storage = LazyMemmapStorage(max_size=max_size, scratch_dir=str(scratch_dir))
    else:
        storage = LazyTensorStorage(max_size=max_size)
    return TensorDictReplayBuffer(storage=storage)


def populate_offline_buffer(
    *,
    dataset: EpisodeDataset,
    rb: TensorDictReplayBuffer,
    action_scaler: ActionScaler,
    state_standardizer: StateStandardizer,
    n_steps: int = 3,
    gamma: float = 0.99,
    base_policy: nn.Module | None = None,
    use_base_policy_for_base_actions: bool = True,
    device: str | torch.device = "cpu",
) -> int:
    """Convert EpisodeDataset demonstrations into n-step residual transitions in offline_rb."""
    dev = torch.device(device)
    scaler_cpu = action_scaler.to("cpu")
    stdizer_cpu = state_standardizer.to("cpu")
    if base_policy is not None:
        base_policy.to(dev)
        base_policy.eval()

    total_added = 0
    for ep in dataset.iter_episodes():
        T_frames = ep["state"].shape[0]
        if T_frames < 2:
            continue

        if use_base_policy_for_base_actions and base_policy is not None:
            base_policy.reset()
            base_nactions = []
            for t in range(T_frames):
                raw_obs = {
                    STATE_KEY: torch.from_numpy(ep["state"][t]).unsqueeze(0).to(dev),
                    MAIN_CAM_KEY: (torch.from_numpy(ep["main_img"][t]).float() / 255.0).unsqueeze(0).to(dev),
                    WRIST_CAM_KEY: (torch.from_numpy(ep["wrist_img"][t]).float() / 255.0).unsqueeze(0).to(dev),
                }
                with torch.no_grad():
                    ba_deg = base_policy.select_action(raw_obs).squeeze(0).cpu()
                base_nactions.append(scaler_cpu.scale(ba_deg))
            base_naction_seq = torch.stack(base_nactions, dim=0)
        else:
            base_naction_seq = scaler_cpu.scale(torch.from_numpy(ep["action"]))

        std_states = stdizer_cpu.standardize(torch.from_numpy(ep["state"]))
        gt_actions_scaled = scaler_cpu.scale(torch.from_numpy(ep["action"]))
        main_u8 = torch.from_numpy(ep["main_img"])
        wrist_u8 = torch.from_numpy(ep["wrist_img"])

        L = T_frames - 1
        dones = torch.zeros(L, dtype=torch.bool)
        dones[-1] = True
        rewards = torch.zeros(L, dtype=torch.float32)
        rewards[-1] = 1.0

        # Pad terminal next.obs base_action with zeros to match online terminal convention
        next_base = base_naction_seq[1:].clone()
        next_base[-1].zero_()

        ep_td = TensorDict(
            {
                "obs": TensorDict(
                    {
                        STATE_KEY: std_states[:-1],
                        BASE_ACTION_KEY: base_naction_seq[:-1],
                        MAIN_CAM_KEY: main_u8[:-1],
                        WRIST_CAM_KEY: wrist_u8[:-1],
                    },
                    batch_size=[L],
                ),
                "action": gt_actions_scaled[:-1],
                "next": TensorDict(
                    {
                        "obs": TensorDict(
                            {
                                STATE_KEY: std_states[1:],
                                BASE_ACTION_KEY: next_base,
                                MAIN_CAM_KEY: main_u8[1:],
                                WRIST_CAM_KEY: wrist_u8[1:],
                            },
                            batch_size=[L],
                        ),
                        "done": dones,
                        "reward": rewards,
                    },
                    batch_size=[L],
                ),
            },
            batch_size=[L],
        )
        ep_ms = compute_episode_multistep(ep_td, n_steps=n_steps, gamma=gamma)
        rb.extend(ep_ms)
        total_added += L

    return total_added
