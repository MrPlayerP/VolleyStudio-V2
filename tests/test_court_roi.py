"""CourtROI: play-volume hull, net-tape strip and metric scale from calibration (any camera)."""

from __future__ import annotations

import numpy as np
import pytest
from synthetic_cam import Cam

from backend.perception.court_calibrator import CourtROI
from backend.schemas.rules_config import RuleSetName, get_rule_profile

RULES = get_rule_profile(RuleSetName.NCAA_WOMEN)
ENDLINE = Cam((4.5, 27.0, 7.0), (4.5, 9.0, 0.5), 1400.0)
SIDELINE = Cam((-12.0, 9.0, 6.0), (4.5, 9.0, 0.5), 1200.0)
SMALL = Cam((4.5, 27.0, 7.0), (4.5, 9.0, 0.5), 700.0, size=(960, 540))  # same view, half resolution


@pytest.mark.parametrize("cam", [ENDLINE, SIDELINE], ids=["endline", "sideline"])
def test_contains_accepts_play_volume_and_rejects_rays_that_miss_it(cam: Cam) -> None:
    roi = CourtROI(cam.calib(), RULES)
    for xyz in [(4.5, 9.0, 3.0), (0.0, 0.0, 0.0), (9.0, 18.0, 0.0), (4.5, 2.0, 5.0), (-1.0, 20.0, 1.0)]:
        assert roi.contains(tuple(cam.project(np.array(xyz))[0]))
    w, h = cam.size
    assert not roi.contains((w * 5.0, h * 5.0))  # far outside the image and play volume
    assert not roi.contains((-w * 5.0, h * 0.5))


def test_roi_is_resolution_independent() -> None:
    big, small = CourtROI(ENDLINE.calib(), RULES), CourtROI(SMALL.calib(), RULES)
    for xyz in [(4.5, 9.0, 3.0), (0.5, 17.5, 0.2), (8.5, 0.5, 2.0), (4.5, 24.0, 0.0)]:
        pb, ps = ENDLINE.project(np.array(xyz))[0], SMALL.project(np.array(xyz))[0]
        assert big.contains(tuple(pb)) == small.contains(tuple(ps))
    # metric scale follows the image scale
    assert big.px_per_m() == pytest.approx(2.0 * small.px_per_m(), rel=0.02)


@pytest.mark.parametrize("cam", [ENDLINE, SIDELINE], ids=["endline", "sideline"])
def test_net_band_is_the_tape_strip_only(cam: Cam) -> None:
    roi = CourtROI(cam.calib(), RULES)
    z = RULES.net_height_m
    assert roi.in_net_band(tuple(cam.project(np.array([4.5, 9.0, z]))[0]))
    assert not roi.in_net_band(tuple(cam.project(np.array([4.5, 9.0, z + 1.2]))[0]))  # well above tape
    assert not roi.in_net_band(tuple(cam.project(np.array([4.5, 5.0, z]))[0]))  # same height, off the net


def test_px_per_m_grows_toward_the_camera() -> None:
    roi = CourtROI(ENDLINE.calib(), RULES)
    far = tuple(ENDLINE.project(np.array([4.5, 1.0, 0.0]))[0])
    near = tuple(ENDLINE.project(np.array([4.5, 17.0, 0.0]))[0])
    assert roi.px_per_m(near) > roi.px_per_m(far) > 0.0
