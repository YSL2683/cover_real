from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from cover_real.data.episode_dataset import EpisodeRecorder
from cover_real.runtime.ipc import DEFAULT_AUTHKEY, EpisodeServer


class DemoDataServer:
    """Centralized Server-PC receiver saving teleoperated episodes streamed from a remote Robot PC."""

    def __init__(
        self,
        *,
        dataset_dir: str | Path,
        robot_type: str,
        fps: float,
        state_dim: int,
        action_dim: int,
        host: str = "0.0.0.0",
        port: int = 6120,
        authkey: bytes = DEFAULT_AUTHKEY,
    ):
        self.recorder = EpisodeRecorder(
            root_dir=dataset_dir,
            robot_type=robot_type,
            fps=fps,
            state_dim=state_dim,
            action_dim=action_dim,
        )
        self._lock = threading.Lock()
        self.server = EpisodeServer(host=host, port=port, authkey=authkey)
        self.server.set_rpc_handler("get_status", self._handle_status)
        self.server.set_rpc_handler("save_demo_episode", self._handle_save)

    @property
    def address(self) -> tuple[str, int]:
        return self.server.address

    def start(self) -> None:
        self.server.start()

    def stop(self) -> None:
        self.server.stop()

    def _handle_status(self, _: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "num_saved_episodes": self.recorder.num_saved_episodes,
                "robot_type": self.recorder.robot_type,
                "state_dim": self.recorder.state_dim,
                "action_dim": self.recorder.action_dim,
            }

    def _handle_save(self, msg: dict[str, Any]) -> dict[str, Any]:
        states = msg["states"]
        actions = msg["actions"]
        main_imgs = msg["main_imgs"]
        wrist_imgs = msg["wrist_imgs"]
        T = int(states.shape[0])

        with self._lock:
            self.recorder.discard_episode()
            for t in range(T):
                self.recorder.add_step(
                    state=states[t],
                    main_img=main_imgs[t],
                    wrist_img=wrist_imgs[t],
                    action=actions[t],
                )
            ep_id = self.recorder.save_episode()
            total = self.recorder.num_saved_episodes
        return {"ok": True, "episode_id": ep_id, "num_saved_episodes": total}
