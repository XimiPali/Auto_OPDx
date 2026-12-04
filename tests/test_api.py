"""Tests for ``Auto_OPDx.api``: ``align_plate`` and ``align_cell``.

Two groups:

* **Always run** (no data needed): settings and input checks, image arrays,
  the time limit. These fail fast and run in milliseconds.
* **Real plate** (skipped when ``data/`` is absent, as on a fresh clone): the
  functions give exactly the numbers ``align-plates`` writes, return every
  cell in the documented order, and refuse photos that cannot be aligned.
  Each solve of a plate takes ~3 s; this group takes ~35 s.
"""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from Auto_OPDx.alignment.plate import time_limit
from Auto_OPDx.alignment.rgb import to_rgb8
from Auto_OPDx.api import AlignedCell, AlignedPlate, align_cell, align_plate

REPO = Path(__file__).resolve().parents[1]
PLATE = "9-24-2025_P6"          # a typical plate: 64/64 cells, ~8 um registration
SCAN = REPO / "data" / "opdx" / f"{PLATE}.OPDx"
PHOTO = REPO / "data" / "rgb" / "img" / f"{PLATE}.jpg"
OTHER = "10-06-2025_P2"         # a second plate, for the wrong-photo check

needs_data = pytest.mark.skipif(
    not (SCAN.is_file() and PHOTO.is_file()),
    reason="real plate data not present (data/ is not in git)",
)


# ------------------------------------------------------ settings and inputs --

@pytest.mark.parametrize("bad", [
    dict(centre="centroid"),
    dict(photo_crop="pixels"),
    dict(rows=1),
    dict(cols=8.0),
    dict(rows=True),
    dict(photo_px=0),
    dict(height_px=1),
    dict(label_um=-5.0),
    dict(label_um=float("nan")),
    dict(photo_window_px=0),
])
def test_bad_settings_are_rejected_before_any_work(tmp_path, bad):
    """The files do not exist: a settings error must be reported first."""
    with pytest.raises(ValueError):
        align_plate(tmp_path / "no.jpg", tmp_path / "no.OPDx", **bad)


def test_missing_photo_is_reported_by_name(tmp_path):
    scan = tmp_path / "P1.OPDx"
    scan.write_bytes(b"\x00" * 2048)
    with pytest.raises(FileNotFoundError, match="photo not found: .*nope.jpg"):
        align_plate(tmp_path / "nope.jpg", scan)


def test_missing_scan_is_reported_by_name(tmp_path):
    photo = tmp_path / "P1.png"
    cv2.imwrite(str(photo), np.full((32, 32, 3), 200, np.uint8))
    with pytest.raises(FileNotFoundError, match="scan not found: .*nope.OPDx"):
        align_plate(photo, tmp_path / "nope.OPDx")


def test_scan_must_be_a_file_not_an_array(tmp_path):
    with pytest.raises(FileNotFoundError, match="path to an .OPDx file"):
        align_plate(np.zeros((32, 32, 3), np.uint8), np.zeros((10, 10)))


def test_truncated_scan_fails_instead_of_hanging(tmp_path):
    """The .OPDx reader loops forever on a short file; this must raise."""
    photo = tmp_path / "P1.png"
    cv2.imwrite(str(photo), np.full((32, 32, 3), 200, np.uint8))
    scan = tmp_path / "P1.OPDx"
    scan.write_bytes(b"\x00" * 64)
    with pytest.raises(ValueError, match="empty or truncated"):
        align_plate(photo, scan)


@pytest.mark.parametrize("row,col", [(8, 0), (0, 8), (-1, 0), (2.0, 3), (None, 3)])
def test_align_cell_rejects_positions_outside_the_grid(tmp_path, row, col):
    with pytest.raises(ValueError, match="within a 8 x 8 grid"):
        align_cell(tmp_path / "no.jpg", tmp_path / "no.OPDx", row, col)


def test_align_cell_checks_against_the_grid_size_it_was_given(tmp_path):
    with pytest.raises(ValueError, match="within a 4 x 6 grid"):
        align_cell(tmp_path / "no.jpg", tmp_path / "no.OPDx", 4, 0, rows=4, cols=6)


# ------------------------------------------------------------ image arrays --

def test_rgb_uint8_array_is_used_unchanged():
    img = np.random.default_rng(0).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    out = to_rgb8(img)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, img)


@pytest.mark.parametrize("shape", [(20, 30), (20, 30, 1)])
def test_greyscale_array_becomes_three_equal_channels(shape):
    img = np.random.default_rng(1).integers(0, 256, shape, dtype=np.uint8)
    out = to_rgb8(img)
    assert out.shape == (20, 30, 3)
    np.testing.assert_array_equal(out[..., 0], img.reshape(20, 30))
    np.testing.assert_array_equal(out[..., 0], out[..., 2])


def test_alpha_channel_is_dropped():
    img = np.random.default_rng(2).integers(0, 256, (20, 30, 4), dtype=np.uint8)
    np.testing.assert_array_equal(to_rgb8(img), img[..., :3])


def test_12bit_array_keeps_its_contrast():
    """As for files: scaled by its own range, not by 65535."""
    img = np.linspace(0, 4095, 20 * 30).reshape(20, 30).astype(np.uint16)
    out = to_rgb8(img)
    assert out.max() >= 250 and out.min() == 0


def test_float_array_in_0_1_is_accepted():
    img = np.random.default_rng(3).random((20, 30, 3)).astype(np.float32)
    out = to_rgb8(img)
    assert out.dtype == np.uint8 and out.shape == (20, 30, 3)
    assert out.max() >= 250


@pytest.mark.parametrize("img", [
    np.zeros((4, 20, 30, 3), np.uint8),        # a stack, not an image
    np.zeros((20, 30, 2), np.uint8),
    np.zeros((20, 30), bool),
    np.zeros((20, 30), np.float32),            # blank: no dynamic range
])
def test_unusable_arrays_are_rejected(img):
    with pytest.raises(ValueError):
        to_rgb8(img)


# -------------------------------------------------------------- time limit --

def test_time_limit_interrupts_a_stuck_call():
    with pytest.raises(TimeoutError, match="stuck"):
        with time_limit(1, "stuck"):
            time.sleep(3)


@pytest.mark.parametrize("seconds", [0, None])
def test_time_limit_can_be_disabled(seconds):
    with time_limit(seconds, "never"):
        pass


def test_time_limit_is_ignored_off_the_main_thread():
    """signal.signal raises on worker threads; the limit must not."""
    errors = []

    def work():
        try:
            with time_limit(5, "never"):
                pass
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert errors == []


# -------------------------------------------------------------- real plate --

@pytest.fixture(scope="module")
def plate() -> AlignedPlate:
    return align_plate(PHOTO, SCAN)


@needs_data
def test_matches_what_align_plates_writes(plate, tmp_path):
    """Same pipeline, same defaults: every stored array must be identical."""
    from Auto_OPDx.alignment.cli import main

    img, lab, out = tmp_path / "img", tmp_path / "lab", tmp_path / "out"
    img.mkdir()
    lab.mkdir()
    shutil.copy(PHOTO, img / PHOTO.name)
    shutil.copy(SCAN, lab / SCAN.name)
    assert main(["--images", str(img), "--labels", str(lab), "--out", str(out),
                 "--no-qc", "--quiet"]) == 0
    z = np.load(out / "plates" / f"{PLATE}.npz")

    kept = plate.usable_cells
    np.testing.assert_array_equal(plate.photo_crops, z["photo_crops"])
    np.testing.assert_array_equal(plate.height_crops, z["height_crops"])
    np.testing.assert_array_equal(plate.row_col, z["row_col"])
    assert [c.name for c in kept] == list(z["cell_names"])
    for ours, key in ((lambda c: c.height_um, "height_um"),
                      (lambda c: c.height_p95_um, "height_p95_um"),
                      (lambda c: c.overhang, "overhang")):
        np.testing.assert_array_equal(
            np.array([ours(c) for c in kept], np.float32), z[key])
    np.testing.assert_array_equal(
        [c.photo_centred_on_pad for c in kept], z["photo_centre_detected"].astype(bool))
    np.testing.assert_array_equal(
        [c.scan_centred_on_pad for c in kept], z["hm_centre_detected"].astype(bool))
    q = plate.quality
    for key in ("cross_rmse_um", "scan_rmse_um", "photo_rmse_px", "pitch_um", "tilt_pp_um"):
        assert np.float32(q[key]) == z[key], key
    assert q["photo_window_px"] == int(z["photo_window_px"])


@needs_data
def test_every_cell_comes_back_in_row_major_order(plate):
    assert len(plate.cells) == 64
    for i, c in enumerate(plate.cells):
        assert isinstance(c, AlignedCell)
        assert (c.row, c.col) == divmod(i, 8)
        assert plate.cell(c.row, c.col) is c
    assert plate.cell(3, 7).name == f"{PLATE}_r03_c07"


@needs_data
def test_crops_have_the_documented_shapes(plate):
    c = plate.cell(3, 7)
    assert c.photo.shape == (96, 96, 3) and c.photo.dtype == np.uint8
    assert c.height.shape == (32, 32) and c.height.dtype == np.float32
    n = plate.quality["n_cells"]
    assert plate.photo_crops.shape == (n, 96, 96, 3)
    assert plate.height_crops.shape == (n, 32, 32)


@needs_data
def test_heights_grid_matches_the_cells(plate):
    grid = plate.heights_um
    assert grid.shape == (8, 8)
    for c in plate.cells:
        assert grid[c.row, c.col] == c.height_um
    # tilt removed: pads stand a few um to ~20 um above the substrate
    assert np.all((grid > 2) & (grid < 40))


@needs_data
def test_quality_reports_a_good_registration(plate):
    q = plate.quality
    assert q["n_cells"] == 64
    assert q["cross_rmse_um"] < 15          # typical plate: ~8 um, 3% of a cell
    assert 250 < q["pitch_um"] < 290
    assert "64/64 cells" in repr(plate)


@needs_data
def test_align_cell_returns_the_same_cell_as_align_plate(plate):
    one = align_cell(PHOTO, SCAN, 3, 7)
    ref = plate.cell(3, 7)
    np.testing.assert_array_equal(one.photo, ref.photo)
    np.testing.assert_array_equal(one.height, ref.height)
    assert one.height_um == ref.height_um


@needs_data
def test_photo_as_an_array_gives_the_same_result_as_the_file(plate):
    from Auto_OPDx.alignment.rgb import load_rgb

    from_array = align_plate(load_rgb(PHOTO), SCAN)
    np.testing.assert_array_equal(from_array.photo_crops, plate.photo_crops)
    np.testing.assert_array_equal(from_array.height_crops, plate.height_crops)


def _close_up() -> np.ndarray:
    """The middle of the photo, enlarged 2.5x: about a 3x3 block of pads,
    roughly what a 10x objective on the current sensor sees."""
    from Auto_OPDx.alignment.rgb import load_rgb

    img = load_rgb(PHOTO)
    h, w = img.shape[:2]
    part = img[int(h * 0.30):int(h * 0.65), int(w * 0.30):int(w * 0.62)]
    return cv2.resize(part, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)


@needs_data
def test_a_close_up_of_part_of_the_grid_is_refused():
    """Regression: without the check this returned '64/64 cells' of wrong pairs."""
    with pytest.raises(ValueError, match="do not form a full 8 x 8 grid"):
        align_plate(_close_up(), SCAN)


@needs_data
def test_check_false_returns_the_result_anyway():
    p = align_plate(_close_up(), SCAN, check=False)
    assert p.quality["cross_median_um"] > 50          # clearly not aligned


@needs_data
def test_a_rotated_photo_is_refused():
    from Auto_OPDx.alignment.rgb import load_rgb

    rotated = np.ascontiguousarray(np.rot90(load_rgb(PHOTO)))
    with pytest.raises(ValueError, match="do not line up"):
        align_plate(rotated, SCAN)


@needs_data
def test_align_plates_reports_a_close_up_as_failed(tmp_path, capsys):
    """The command-line tool applies the same check: nothing is written."""
    from Auto_OPDx.alignment.cli import main

    img, lab, out = tmp_path / "img", tmp_path / "lab", tmp_path / "out"
    img.mkdir()
    lab.mkdir()
    cv2.imwrite(str(img / f"{PLATE}.png"), cv2.cvtColor(_close_up(), cv2.COLOR_RGB2BGR))
    shutil.copy(SCAN, lab / SCAN.name)
    assert main(["--images", str(img), "--labels", str(lab), "--out", str(out),
                 "--no-qc", "--quiet"]) == 1
    assert "do not form a full 8 x 8 grid" in capsys.readouterr().out
    assert not (out / "plates" / f"{PLATE}.npz").exists()


THIN_SCAN = REPO / "data" / "opdx" / "6-18-2025_P3.OPDx"
THIN_PHOTO = REPO / "data" / "rgb" / "img" / "6-18-2025_P3.jpg"


@pytest.mark.skipif(not (THIN_SCAN.is_file() and THIN_PHOTO.is_file()),
                    reason="real plate data not present")
def test_a_very_thin_chip_aligns_correctly():
    """Regression: 6-18-2025_P3's pads are only ~2-3.5 um tall. The fixed 2 um
    detection floor missed its faintest rows, the grid put a phantom row in the
    quadrant gap, and every pair above it was a row off (median pairing error
    42 um). With the noise-based floor all 64 pads are found."""
    from Auto_OPDx.alignment.dataset import solve_plate

    hm = solve_plate(THIN_SCAN)
    assert hm.fit.coverage(hm.centres) == 1.0           # no empty grid row
    p = align_plate(THIN_PHOTO, THIN_SCAN)              # passes the check
    assert p.quality["n_cells"] == 64
    assert p.quality["cross_median_um"] < 12            # was 42 um


@needs_data
def test_crop_sizes_follow_the_settings():
    p = align_plate(PHOTO, SCAN, photo_px=64, height_px=16)
    c = p.cell(0, 0)
    assert c.photo.shape == (64, 64, 3)
    assert c.height.shape == (16, 16)
    assert p.settings["photo_px"] == 64
