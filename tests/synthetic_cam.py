"""Shared synthetic pinhole camera for geometry tests (pure numpy, no assets)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from backend.schemas.telemetry import CameraCalibration


@dataclass(frozen=True)
class Cam:
    center: tuple[float, float, float]
    look_at: tuple[float, float, float]
    f: float
    size: tuple[int, int] = (1920, 1080)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.size[0] / 2], [0, self.f, self.size[1] / 2], [0, 0, 1.0]])

    @property
    def R(self) -> np.ndarray:
        c, tgt = np.asarray(self.center), np.asarray(self.look_at)
        z = (tgt - c) / np.linalg.norm(tgt - c)
        x = np.cross(z, [0.0, 0.0, 1.0])
        x /= np.linalg.norm(x)
        return np.vstack([x, np.cross(z, x), z])

    @property
    def P(self) -> np.ndarray:
        return self.K @ np.hstack([self.R, (-self.R @ np.asarray(self.center)).reshape(3, 1)])

    def project(self, xyz: np.ndarray) -> np.ndarray:
        xyz = np.atleast_2d(xyz)
        h = np.hstack([xyz, np.ones((len(xyz), 1))]) @ self.P.T
        return h[:, :2] / h[:, 2:3]

    def calib(self) -> CameraCalibration:
        H = self.P[:, [0, 1, 3]]
        H = H / H[2, 2]
        rvec, _ = cv2.Rodrigues(self.R)
        t = -self.R @ np.asarray(self.center)
        return CameraCalibration(
            image_size=self.size,
            K=self.K.tolist(),
            rvec=tuple(rvec.ravel()),
            tvec=tuple(t),
            R=self.R.tolist(),
            P=self.P.tolist(),
            H_court_to_image=H.tolist(),
            H_image_to_court=np.linalg.inv(H).tolist(),
            focal_estimated=False,
            reprojection_rms_px=0.0,
            reprojection_max_px=0.0,
            n_points=0,
            camera_center_m=self.center,
        )
