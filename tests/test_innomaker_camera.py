from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from cover_real.cameras import OpenCVCamera, create_camera, discover_v4l2_cameras


class _FakeVideoCapture:
    def __init__(self, device, backend=cv2.CAP_ANY):
        self.device = device
        self.backend = backend
        self.props: list[tuple[int, float]] = []
        self.released = False
        self._frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Pure blue in BGR -> should become (0, 0, 255) in RGB at top-left
        self._frame[:, :] = (255, 10, 20)  # BGR -> RGB=(20, 10, 255)

    def isOpened(self) -> bool:
        return True

    def set(self, prop_id: int, value: float) -> bool:
        self.props.append((prop_id, value))
        return True

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return 640.0
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return 480.0
        if prop_id == cv2.CAP_PROP_FPS:
            return 30.0
        return 0.0

    def read(self):
        return True, self._frame.copy()

    def release(self) -> None:
        self.released = True


def test_innomaker_camera_v4l2_controls_bgr_to_rgb_crop_and_rotation():
    created: list[_FakeVideoCapture] = []

    def _factory(device, backend=cv2.CAP_ANY):
        cap = _FakeVideoCapture(device, backend)
        created.append(cap)
        return cap

    with patch("cover_real.cameras.opencv_camera.cv2.VideoCapture", side_effect=_factory):
        cam = create_camera(
            {
                "type": "innomaker",
                "index_or_path": "2",
                "width": 640,
                "height": 480,
                "fps": 30,
                "fourcc": "MJPG",
                "crop": [0, 0, 320, 240],
                "rotation": 90,
                "auto_exposure": False,
                "exposure": 150,
                "auto_wb": False,
                "wb_temperature": 4600,
            }
        )
        assert isinstance(cam, OpenCVCamera)
        assert cam.index_or_path == 2

        cam.connect()
        try:
            assert cam.is_connected()
            cap = created[0]
            # On Linux, integer camera indices must also open via V4L2 so MJPG & exposure controls work
            assert cap.backend == cv2.CAP_V4L2

            prop_ids = [p[0] for p in cap.props]
            # FOURCC must be configured before width/height/fps for UVC MJPG modes
            assert prop_ids.index(cv2.CAP_PROP_FOURCC) < prop_ids.index(cv2.CAP_PROP_FRAME_WIDTH)
            prop_map = dict(cap.props)
            assert prop_map[cv2.CAP_PROP_AUTO_EXPOSURE] == 1
            assert prop_map[cv2.CAP_PROP_EXPOSURE] == 150.0
            assert prop_map[cv2.CAP_PROP_AUTO_WB] == 0
            assert prop_map[cv2.CAP_PROP_WB_TEMPERATURE] == 4600.0

            img = cam.get_image()
            # Cropped to (H=240, W=320), then rotated 90 deg clockwise -> (H=320, W=240, 3)
            assert img.shape == (320, 240, 3)
            assert tuple(img[0, 0].tolist()) == (20, 10, 255)
            health = cam.get_health()
            assert health["connected"] is True
            assert health["type"] == "innomaker"
            assert health["frame_age_ms"] is not None and health["frame_age_ms"] >= 0.0
            assert health["width"] == 640 and health["height"] == 480 and health["fps"] == 30
        finally:
            cam.disconnect()
        assert not cam.is_connected()
        assert cap.released


def test_discover_v4l2_cameras_deduplicates_by_path_and_reads_sysfs_name(tmp_path: Path):
    dev_dir = tmp_path / "dev"
    by_path_dir = dev_dir / "v4l" / "by-path"
    sysfs_dir = tmp_path / "sys" / "class" / "video4linux" / "video0"
    by_path_dir.mkdir(parents=True)
    sysfs_dir.mkdir(parents=True)

    video0 = dev_dir / "video0"
    video0.write_text("")
    symlink0 = by_path_dir / "pci-0000:00:14.0-usb-0:1:1.0-video-index0"
    symlink0.symlink_to(video0)
    (sysfs_dir / "name").write_text("Innomaker U20CAM-1080P\n")

    with patch("cover_real.cameras.opencv_camera.cv2.VideoCapture", side_effect=_FakeVideoCapture):
        found = discover_v4l2_cameras(dev_root=dev_dir, sysfs_root=tmp_path / "sys" / "class" / "video4linux")

    assert len(found) == 1
    assert found[0]["path"] == str(symlink0)
    assert found[0]["device"] == str(video0.resolve())
    assert found[0]["name"] == "Innomaker U20CAM-1080P"
    assert found[0]["width"] == 640
    assert found[0]["height"] == 480
