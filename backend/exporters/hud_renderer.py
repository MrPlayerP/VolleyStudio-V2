"""Annotated HUD overlay video renderer (court lines, tracked players, ball trail, skill strip).

Per frame it draws:

* projected court lines (``court_calibrator.draw_court_overlay``);
* on-court :class:`TrackedPerson` boxes coloured by ``side_a`` / ``side_b`` with
  ``ID<track_id> #<jersey>`` labels;
* a rolling ~15-frame ball trail, the current ball marker and the live 3D ball speed (km/h);
* an expanding contact flash with the skill code at each :class:`SkillEvent` contact;
* a HUD strip along the bottom with the recent committed skill codes (+ evaluation) and the
  current :class:`RotationState`.

Video is encoded as H.264 through PyAV (``libx264``), falling back to OpenCV ``mp4v``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from types import TracebackType
from typing import Self

import av
import cv2
import numpy as np

from backend.perception.court_calibrator import draw_court_overlay
from backend.schemas.rules_config import RuleProfile
from backend.schemas.telemetry import (
    BallisticSegment3D,
    BallObservation2D,
    CameraCalibration,
    RallyTelemetry,
    SkillEvent,
    TrackedPerson,
    VideoFrame,
)

Color = tuple[int, int, int]
SIDE_COLORS: dict[str, Color] = {"side_a": (255, 150, 40), "side_b": (50, 120, 255)}  # BGR
EVAL_COLORS: dict[str, Color] = {
    "#": (80, 220, 80),
    "+": (160, 230, 120),
    "!": (200, 200, 200),
    "-": (60, 180, 255),
    "/": (60, 120, 255),
    "=": (60, 60, 255),
}
WHITE: Color = (255, 255, 255)
BALL_COLOR: Color = (0, 255, 255)
FLASH_COLOR: Color = (0, 215, 255)


def smooth_ball_for_display(
    observations: Sequence[BallObservation2D],
    segments: Sequence[BallisticSegment3D] = (),
    calibs: Mapping[int, CameraCalibration] | None = None,
    contact_frames: Iterable[int] = (),
    *,
    max_gap_frames: int = 4,
    max_gap_dist_px: float = 140.0,
) -> dict[int, tuple[float, float]]:
    """Conservative display-only 2D ball smoother: linear bridge for <=4-frame, <=140px gaps."""
    del segments, calibs  # never extrapolate or back-project noisy 3D arcs onto the HUD
    raw: dict[int, tuple[float, float]] = {o.frame_idx: o.pixel_xy for o in observations}
    if not raw:
        return {}
    filled = dict(raw)
    contacts = set(contact_frames)

    obs_frames = sorted(raw.keys())
    for idx in range(len(obs_frames) - 1):
        fa, fb = obs_frames[idx], obs_frames[idx + 1]
        gap = fb - fa
        if not (2 <= gap <= max_gap_frames):
            continue
        if any(fa < cf < fb for cf in contacts):
            continue
        pa, pb = raw[fa], raw[fb]
        dist = ((pb[0] - pa[0]) ** 2 + (pb[1] - pa[1]) ** 2) ** 0.5
        if dist > max_gap_dist_px:
            continue
        for f in range(fa + 1, fb):
            alpha = (f - fa) / gap
            filled[f] = (pa[0] + alpha * (pb[0] - pa[0]), pa[1] + alpha * (pb[1] - pa[1]))
    return filled


class HudRenderer:
    """Stateless-per-frame renderer built from one rally's telemetry."""

    def __init__(
        self,
        rally: RallyTelemetry,
        rule_profile: RuleProfile,
        observations: Sequence[BallObservation2D] = (),
        *,
        rallies: Sequence[RallyTelemetry] = (),
        calibs: Mapping[int, CameraCalibration] | None = None,
        trail_len: int = 18,
        flash_frames: int = 10,
        strip_chips: int = 8,
    ) -> None:
        self.rally = rally
        self.rallies = sorted(
            (r for r in rallies if r.events), key=lambda r: min(e.frame_idx for e in r.events)
        )
        self._rally_starts = [min(e.frame_idx for e in r.events) for r in self.rallies]
        self.rules = rule_profile
        self.trail_len = trail_len
        self.flash_frames = flash_frames
        self.strip_chips = strip_chips
        self._events = sorted(rally.events, key=lambda e: e.frame_idx)
        contact_fs = [e.frame_idx for e in self._events]
        self._ball_px = (
            smooth_ball_for_display(observations, rally.segments, calibs, contact_fs)
            if calibs is not None
            else {o.frame_idx: o.pixel_xy for o in observations}
        )
        first_event_frame = self._events[0].frame_idx if self._events else 0
        self._speed_kmh: dict[int, float] = {}
        for seg in rally.segments:
            for st in seg.states:
                if st.frame_idx < first_event_frame:
                    continue
                v = st.ball.velocity_xyz_mps
                if v is not None:
                    self._speed_kmh[st.frame_idx] = float(np.linalg.norm(v) * 3.6)

    # ------------------------------------------------------------------ helpers
    def rally_at(self, frame_idx: int, lead: int = 30) -> RallyTelemetry:
        """Rally owning ``frame_idx`` (a rally starts ``lead`` frames before its first event)."""
        chosen = self.rally if not self.rallies else self.rallies[0]
        for r, start in zip(self.rallies, self._rally_starts, strict=True):
            if start - lead <= frame_idx:
                chosen = r
        return chosen

    def _ball_near(self, frame_idx: int, tol: int = 3) -> tuple[float, float] | None:
        for d in sorted(range(-tol, tol + 1), key=abs):
            if (frame_idx + d) in self._ball_px:
                return self._ball_px[frame_idx + d]
        return None

    def trail(self, frame_idx: int) -> list[tuple[float, float]]:
        lo = frame_idx - self.trail_len + 1
        return [self._ball_px[f] for f in range(lo, frame_idx + 1) if f in self._ball_px]

    def speed_kmh(self, frame_idx: int) -> float | None:
        return self._speed_kmh.get(frame_idx)

    def events_until(self, frame_idx: int) -> list[SkillEvent]:
        return [e for e in self._events if e.frame_idx <= frame_idx]

    # ------------------------------------------------------------------ drawing
    def _draw_people(self, img: np.ndarray, persons: Iterable[TrackedPerson], s: float) -> None:
        for p in persons:
            if not p.is_on_court:
                continue
            color = SIDE_COLORS.get(p.court_side or "", WHITE)
            x1, y1, x2, y2 = (int(v) for v in p.bbox_xyxy)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, max(2, round(2 * s)), cv2.LINE_AA)
            label = f"ID{p.track_id}" + (f" #{p.jersey_number}" if p.jersey_number else "")
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, 1)
            cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
            cv2.putText(img, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s,
                        (0, 0, 0), 1, cv2.LINE_AA)

    def _draw_ball(self, img: np.ndarray, frame_idx: int, s: float) -> None:
        pts = self.trail(frame_idx)
        n = len(pts)
        if n >= 2:
            overlay = img.copy()
            for k in range(1, n):
                a = (k / n) ** 1.35
                p0 = (round(pts[k - 1][0]), round(pts[k - 1][1]))
                p1 = (round(pts[k][0]), round(pts[k][1]))
                if ((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2) ** 0.5 > 110.0:
                    continue
                col = (int(30 * a), int(185 + 70 * a), 255)
                cv2.line(overlay, p0, p1, col, max(2, round(6.0 * a * s)), cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.78, img, 0.22, 0, dst=img)
        cur = self._ball_px.get(frame_idx)
        if cur is not None:
            c = (round(cur[0]), round(cur[1]))
            cv2.circle(img, c, round(13 * s), (0, 215, 255), max(1, round(2 * s)), cv2.LINE_AA)
            cv2.circle(img, c, round(8 * s), BALL_COLOR, -1, cv2.LINE_AA)
            cv2.circle(img, c, round(10 * s), (0, 0, 0), 2, cv2.LINE_AA)
            spd = self.speed_kmh(frame_idx)
            txt = f"{spd:.0f} km/h" if spd is not None else "-- km/h"
            cv2.putText(img, txt, (c[0] + round(14 * s), c[1] - round(14 * s)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, txt, (c[0] + round(14 * s), c[1] - round(14 * s)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, BALL_COLOR, 2, cv2.LINE_AA)

    def _draw_flashes(self, img: np.ndarray, frame_idx: int, s: float) -> None:
        for ev in self._events:
            age = frame_idx - ev.frame_idx
            if not 0 <= age <= self.flash_frames:
                continue
            pos = self._ball_near(ev.frame_idx)
            if pos is None:
                continue
            c = (int(pos[0]), int(pos[1]))
            radius = round((14 + 5 * age) * s)
            fade = 1.0 - age / (self.flash_frames + 1)
            cv2.circle(img, c, radius, tuple(int(v * fade) for v in FLASH_COLOR), max(2, round(3 * s)),
                       cv2.LINE_AA)
            label = f"{ev.skill}{ev.evaluation}"
            cv2.putText(img, label, (c[0] - round(20 * s), c[1] - radius - round(8 * s)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0 * s, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(img, label, (c[0] - round(20 * s), c[1] - radius - round(8 * s)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0 * s, EVAL_COLORS[ev.evaluation], 2, cv2.LINE_AA)

    def _draw_strip(self, img: np.ndarray, frame_idx: int, s: float) -> None:
        h, w = img.shape[:2]
        strip_h = round(84 * s)
        top = h - strip_h
        overlay = img.copy()
        cv2.rectangle(overlay, (0, top), (w, h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.72, img, 0.28, 0, dst=img)

        rot = self.rally_at(frame_idx).rotation
        set_label = f"Set {rot.set_number}   " if len(self.rallies) > 1 or rot.set_number > 1 else ""
        status = (
            f"{set_label}Rally {rot.rally_number}   Serve: {rot.serving_side[-1].upper()}   "
            f"Rot A:{rot.side_a_rot} B:{rot.side_b_rot}   Score {rot.score_a}-{rot.score_b}   "
            f"f{frame_idx}"
        )
        cv2.putText(img, status, (round(16 * s), top + round(28 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7 * s, WHITE, 2, cv2.LINE_AA)

        recent = deque(self.events_until(frame_idx), maxlen=self.strip_chips)
        x = round(16 * s)
        y = top + round(66 * s)
        for k, ev in enumerate(recent):
            chip = f"{ev.skill}{ev.evaluation}"
            side_c = SIDE_COLORS[ev.court_side]
            (tw, th), _ = cv2.getTextSize(chip, cv2.FONT_HERSHEY_SIMPLEX, 0.95 * s, 2)
            cw = tw + round(16 * s)
            newest = k == len(recent) - 1
            cv2.rectangle(img, (x, y - th - round(8 * s)), (x + cw, y + round(8 * s)), side_c,
                          -1 if newest else 2)
            cv2.putText(img, chip, (x + round(8 * s), y), cv2.FONT_HERSHEY_SIMPLEX, 0.95 * s,
                        (0, 0, 0) if newest else EVAL_COLORS[ev.evaluation], 2, cv2.LINE_AA)
            x += cw + round(10 * s)

    def render_frame(
        self,
        bgr: np.ndarray,
        frame_idx: int,
        calib: CameraCalibration,
        persons: Iterable[TrackedPerson] = (),
    ) -> np.ndarray:
        """Return an annotated copy of ``bgr`` with identical ``(H, W, 3)`` shape."""
        s = bgr.shape[0] / 1080.0
        out = draw_court_overlay(bgr, calib, self.rules)
        self._draw_people(out, persons, max(s, 0.5))
        self._draw_ball(out, frame_idx, max(s, 0.5))
        self._draw_flashes(out, frame_idx, max(s, 0.5))
        self._draw_strip(out, frame_idx, max(s, 0.5))
        return out


# --------------------------------------------------------------------------- video output
class VideoSink:
    """H.264 ``.mp4`` writer (PyAV ``libx264``; OpenCV ``mp4v`` fallback)."""

    def __init__(self, path: str | Path, size_wh: tuple[int, int], fps: float) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.size = size_wh
        self._container: av.container.OutputContainer | None = None
        self._stream: av.video.stream.VideoStream | None = None
        self._cv: cv2.VideoWriter | None = None
        try:
            self._container = av.open(str(self.path), "w")
            self._stream = self._container.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001))
            self._stream.width, self._stream.height = size_wh[0] - size_wh[0] % 2, size_wh[1] - size_wh[1] % 2
            self._stream.pix_fmt = "yuv420p"
            self._stream.options = {"crf": "20", "preset": "veryfast"}
        except (av.AVError, ValueError):  # pragma: no cover - libx264 unavailable
            if self._container is not None:
                self._container.close()
            self._container = self._stream = None
            self._cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size_wh)
        self.n_frames = 0

    def write(self, bgr: np.ndarray) -> None:
        if bgr.shape[1] != self.size[0] or bgr.shape[0] != self.size[1]:
            raise ValueError(f"frame {bgr.shape[1]}x{bgr.shape[0]} != sink {self.size[0]}x{self.size[1]}")
        if self._stream is not None and self._container is not None:
            img = np.ascontiguousarray(bgr[: self._stream.height, : self._stream.width])
            for pkt in self._stream.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
                self._container.mux(pkt)
        elif self._cv is not None:
            self._cv.write(bgr)
        self.n_frames += 1

    def close(self) -> None:
        if self._container is not None and self._stream is not None:
            for pkt in self._stream.encode():
                self._container.mux(pkt)
            self._container.close()
            self._container = None
        if self._cv is not None:
            self._cv.release()
            self._cv = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, et: type[BaseException] | None, ev: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()


def render_hud_video(
    frames: Iterable[VideoFrame],
    out_path: str | Path,
    renderer: HudRenderer,
    calib_for_frame: CameraCalibration | Callable[[int], CameraCalibration] | Mapping[int, CameraCalibration],
    persons_by_frame: Mapping[int, Sequence[TrackedPerson]],
    fps: float,
) -> Path:
    """Render every frame through ``renderer`` and encode ``out_path`` (``.mp4``)."""

    def calib_of(idx: int) -> CameraCalibration:
        if isinstance(calib_for_frame, CameraCalibration):
            return calib_for_frame
        if callable(calib_for_frame):
            return calib_for_frame(idx)
        return calib_for_frame[idx]

    sink: VideoSink | None = None
    try:
        for fr in frames:
            h, w = fr.image.shape[:2]
            if sink is None:
                sink = VideoSink(out_path, (w, h), fps)
            sink.write(
                renderer.render_frame(fr.image, fr.frame_idx, calib_of(fr.frame_idx),
                                      persons_by_frame.get(fr.frame_idx, ()))
            )
    finally:
        if sink is not None:
            sink.close()
    return Path(out_path)
