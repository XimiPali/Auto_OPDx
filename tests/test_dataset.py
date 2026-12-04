"""Tests for two safeguards in ``alignment/dataset.py`` that need no real data.

* The thin-plate retry in ``solve_plate``: when the fixed 2 um detection floor
  overrides every threshold in the search, the search is repeated with a floor
  set from the plate's own substrate noise.
* ``alignment_problem``: the check both ``align-plates`` and
  ``Auto_OPDx.api.align_plate`` use to refuse a pair that is clearly not
  aligned.

The real-plate regression for both is in ``test_api.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from Auto_OPDx.alignment import dataset
from Auto_OPDx.alignment.dataset import (
    MAX_PAIRING_ERROR,
    MAX_PHOTO_GRID_ERROR,
    alignment_problem,
)


# -------------------------------------------------------- thin-plate retry --

def test_the_floor_sets_every_threshold_only_on_thin_plates():
    top = max(frac for frac, _ in dataset._HM_SEARCH)
    edge = dataset._FEATURE_FLOOR_UM / top            # ~4.44 um
    assert dataset._floor_set_every_threshold(2.71)   # 6-18-2025_P3
    assert dataset._floor_set_every_threshold(edge)
    assert not dataset._floor_set_every_threshold(edge * 1.01)
    assert not dataset._floor_set_every_threshold(10.0)  # a typical plate


def test_noise_floor_tracks_the_substrate_not_the_pads():
    rng = np.random.default_rng(0)
    resid = rng.normal(0.0, 0.04, (900, 75))
    resid[rng.random(resid.shape) < 0.05] = 3.0      # ~5% of samples on pads
    floor = dataset._noise_floor_um(resid)
    assert floor == pytest.approx(5 * 0.04, rel=0.15)
    assert floor < 0.5                                # far below a 2 um pad


def test_noise_floor_never_drops_below_its_minimum():
    assert dataset._noise_floor_um(np.zeros((50, 50))) == dataset._NOISE_FLOOR_MIN_UM


def test_noise_floor_ignores_missing_samples():
    resid = np.random.default_rng(1).normal(0.0, 0.04, (200, 50))
    resid[::7] = np.nan
    assert np.isfinite(dataset._noise_floor_um(resid))


# -------------------------------------------------------- alignment check --

def _solution(photo_rmse_px=2.5, photo_pitch=(250.0, 182.0),
              scan_pitch=(267.0, 263.0), residuals_um=None):
    """The fields alignment_problem reads, with a typical chip's values."""
    if residuals_um is None:
        residuals_um = np.full(64, 7.0)
    return SimpleNamespace(
        hm=SimpleNamespace(plate=SimpleNamespace(name="P1"),
                           fit=SimpleNamespace(pitch=scan_pitch)),
        photo=SimpleNamespace(fit=SimpleNamespace(rows=8, cols=8, pitch=photo_pitch,
                                                  rmse=photo_rmse_px)),
        cross=SimpleNamespace(residuals_um=np.asarray(residuals_um, float)),
    )


def test_a_typical_chip_passes():
    assert alignment_problem(_solution()) is None


def test_a_photo_whose_pads_do_not_form_a_grid_is_refused():
    msg = alignment_problem(_solution(photo_rmse_px=0.5 * 182))
    assert "do not form a full 8 x 8 grid" in msg and "P1" in msg


def test_photo_grid_limit_is_relative_to_the_tighter_pitch():
    just_under = 0.99 * MAX_PHOTO_GRID_ERROR * 182
    just_over = 1.01 * MAX_PHOTO_GRID_ERROR * 182
    assert alignment_problem(_solution(photo_rmse_px=just_under)) is None
    assert alignment_problem(_solution(photo_rmse_px=just_over)) is not None


def test_a_photo_and_scan_that_disagree_are_refused():
    msg = alignment_problem(_solution(residuals_um=np.full(64, 42.0)))
    assert "do not line up" in msg and "42 um" in msg


def test_a_few_damaged_pads_do_not_fail_a_good_chip():
    """The median is used, so outliers on a handful of pads do not count."""
    res = np.full(64, 7.0)
    res[:10] = 90.0
    assert alignment_problem(_solution(residuals_um=res)) is None


def test_pairing_limit_is_relative_to_the_scan_pitch():
    pitch = np.mean((267.0, 263.0))
    under = np.full(64, 0.99 * MAX_PAIRING_ERROR * pitch)
    over = np.full(64, 1.01 * MAX_PAIRING_ERROR * pitch)
    assert alignment_problem(_solution(residuals_um=under)) is None
    assert alignment_problem(_solution(residuals_um=over)) is not None


def test_a_degenerate_photo_grid_is_refused_not_crashed():
    assert alignment_problem(_solution(photo_pitch=(0.0, 0.0))) is not None
