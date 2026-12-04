"""Align one plate photo with its profilometer scan and return the result in memory.

::

    from Auto_OPDx.api import align_plate, align_cell

    plate = align_plate("chip.jpg", "chip.OPDx")
    plate.heights_um            # (8, 8) pad heights, um above the substrate
    plate.cell(3, 7).photo      # (96, 96, 3) uint8 photo crop
    plate.cell(3, 7).height     # (32, 32) float32 height crop, um

    one = align_cell("chip.jpg", "chip.OPDx", row=3, col=7)

Both functions run the same per-plate pipeline as the ``align-plates`` command
(:func:`Auto_OPDx.alignment.dataset.align_pair`), with the same defaults. The
command works on folders and writes files; these return arrays.
``tests/test_api.py`` checks the two give identical numbers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from Auto_OPDx.alignment.dataset import Cell, align_pair, alignment_problem
from Auto_OPDx.alignment.plate import time_limit
from Auto_OPDx.alignment.rgb import to_rgb8

__all__ = ["AlignedCell", "AlignedPlate", "align_cell", "align_plate"]


@dataclass(frozen=True, eq=False)
class AlignedCell:
    """One pad: its photo crop, its height-map crop and its measured height.

    Attributes
    ----------
    plate, row, col
        Which plate and grid slot. Rows and columns use the same numbering as
        the ``align-plates`` outputs, so the two can be joined on ``name``.
    photo
        ``(photo_px, photo_px, 3)`` uint8 RGB crop centred on the pad, or None
        if the photo crop could not be cut.
    height
        ``(height_px, height_px)`` float32 crop of the height map in um, with
        the substrate tilt removed (0 = substrate). Missing scan samples read 0.
        Covers one grid pitch (~267 um) around the pad.
    height_um
        The pad's height: the highest point of the tilt-corrected scan within
        ``label_um`` of the pad centre, read from the raw scan samples (not
        the resampled crop). NaN if the scan has no data there.
    height_p95_um
        95th percentile of the same window; less sensitive to a single spike.
    complete
        True if both crops lie entirely inside their images.
    overhang
        Fraction of the larger crop window that fell outside its image.
    photo_centred_on_pad, scan_centred_on_pad
        True where the crop is centred on the pad the detector found; False
        where no pad was detected in that slot and the crop falls back to the
        grid's predicted position.
    """

    plate: str
    row: int
    col: int
    photo: np.ndarray | None = field(repr=False)
    height: np.ndarray | None = field(repr=False)
    height_um: float
    height_p95_um: float
    complete: bool
    overhang: float
    photo_centred_on_pad: bool
    scan_centred_on_pad: bool

    @property
    def name(self) -> str:
        """``<plate>_rRR_cCC``, the same cell name ``align-plates`` writes."""
        return f"{self.plate}_r{self.row:02d}_c{self.col:02d}"

    @property
    def usable(self) -> bool:
        """Both crops exist and the scan gave a height."""
        return (self.photo is not None and self.height is not None
                and bool(np.isfinite(self.height_um)))


@dataclass(frozen=True, eq=False)
class AlignedPlate:
    """Every cell of one plate, plus how well the plate aligned.

    Attributes
    ----------
    name
        The scan's file name without its extension.
    rows, cols
        Grid size.
    cells
        All ``rows * cols`` cells in row-major order (row 0 first). Use
        :meth:`cell` to look one up by position.
    quality
        How well the plate aligned, using the column names of the
        ``summary.csv`` that ``align-plates`` writes:

        - ``n_cells``: usable cells (both crops and a height)
        - ``n_complete``: cells whose crops lie entirely inside both images
        - ``cross_rmse_um`` / ``cross_max_um``: photo-to-scan registration
          error over the matched pads, root-mean-square and worst, in um
        - ``cross_median_um``: the median of the same errors (not in
          ``summary.csv``); this is what ``check`` tests
        - ``scan_rmse_um`` / ``photo_rmse_px``: how far the detected pads sit
          from the fitted grid, in each instrument's own units
        - ``pitch_um``: fitted pad spacing in the scan
        - ``tilt_pp_um`` / ``tilt_fraction``: the substrate tilt that was
          removed, and its share of the raw height range
        - ``um_per_px_x`` / ``um_per_px_y``: photo scale from the registration
        - ``photo_window_px``: source pixels per photo crop side (0 when
          ``photo_crop="scan"``)
        - ``seconds``: time taken
    settings
        The settings this result was produced with.
    """

    name: str
    rows: int
    cols: int
    cells: tuple[AlignedCell, ...] = field(repr=False)
    quality: dict[str, float] = field(repr=False)
    settings: dict = field(repr=False)

    def cell(self, row: int, col: int) -> AlignedCell:
        """The cell at grid position ``(row, col)``."""
        _check_position(row, col, self.rows, self.cols)
        return self.cells[row * self.cols + col]

    @property
    def usable_cells(self) -> list[AlignedCell]:
        """Cells with both crops and a height, in row-major order.

        These are exactly the cells ``align-plates`` stores in its ``.npz``.
        """
        return [c for c in self.cells if c.usable]

    @property
    def heights_um(self) -> np.ndarray:
        """``(rows, cols)`` pad heights in um; NaN where the scan has no data."""
        grid = np.full((self.rows, self.cols), np.nan)
        for c in self.cells:
            grid[c.row, c.col] = c.height_um
        return grid

    @property
    def photo_crops(self) -> np.ndarray:
        """``(n, photo_px, photo_px, 3)`` uint8, one per usable cell."""
        return np.stack([c.photo for c in self.usable_cells])

    @property
    def height_crops(self) -> np.ndarray:
        """``(n, height_px, height_px)`` float32 um, one per usable cell."""
        return np.stack([c.height for c in self.usable_cells])

    @property
    def row_col(self) -> np.ndarray:
        """``(n, 2)`` grid position of each usable cell, matching the stacks."""
        return np.array([[c.row, c.col] for c in self.usable_cells], dtype=np.int16)

    def __repr__(self) -> str:
        q = self.quality
        return (f"AlignedPlate({self.name!r}, {q['n_cells']}/{self.rows * self.cols} "
                f"cells, registration {q['cross_rmse_um']:.1f} um)")


def align_plate(
    photo: str | Path | np.ndarray,
    scan: str | Path,
    *,
    rows: int = 8,
    cols: int = 8,
    centre: str = "detected",
    photo_crop: str = "sensor",
    photo_px: int = 96,
    height_px: int = 32,
    label_um: float = 110.0,
    photo_window_px: int | None = None,
    timeout: float | None = 180,
    check: bool = True,
) -> AlignedPlate:
    """Align a whole plate: match every pad in the photo with the same pad in the scan.

    Parameters
    ----------
    photo
        The plate photo: a file path (.jpg, .bmp, .png, .tif; 8-bit, 16-bit or
        floating point) or an image array already in memory, taken as RGB.
        The whole grid of pads must be in view.
    scan
        Path to the matching ``.OPDx`` profilometer scan. File names do not
        have to match each other.
    rows, cols
        Grid size. Default 8 x 8.
    centre
        ``"detected"`` (default) centres each crop on the pad the detector
        found; ``"lattice"`` centres every crop on the fitted grid's prediction.
        Study 03 measured mean IoU 0.71 vs 0.63 in favour of ``"detected"``.
    photo_crop
        ``"sensor"`` (default) cuts photo crops square in camera pixels, so the
        pads are undistorted; ``"scan"`` cuts them square in the scan's um.
        See studies/04-instrument-checks for why the two differ.
    photo_px, height_px
        Output size of each photo crop and height crop, in pixels.
    label_um
        Width of the window ``height_um`` is read from, in um.
    photo_window_px
        Source pixels per photo crop side. Default: 95% of the tighter grid
        pitch in the photo.
    timeout
        Give up after this many seconds (default 180; 0 or None disables). The
        ``.OPDx`` reader can hang on a damaged file instead of failing. Only
        works on macOS/Linux and on the main thread; elsewhere it is ignored.
    check
        If True (default), refuse a result that is clearly not aligned: the
        photo's pads do not form a full grid (e.g. a close-up of part of the
        chip), or the photo and the scan disagree by more than about half a
        pad width. All 69 of the dataset's chips pass (see
        ``Auto_OPDx.alignment.dataset.alignment_problem`` for the limits).
        Pass False to get the result anyway, e.g. to
        inspect it. A mirrored photo, a photo rotated 180 degrees, or a
        photo of a *different* chip cannot be detected: every chip has the
        same symmetric grid.

    Returns
    -------
    AlignedPlate

    Raises
    ------
    FileNotFoundError
        If the photo or scan file does not exist.
    ValueError
        For an invalid setting, an unreadable or truncated file, an image
        array of the wrong shape, a plate where no usable cell came out, or
        (with ``check``) a result that is clearly not aligned.
    TimeoutError
        If ``timeout`` expired, which usually means a damaged scan file.
    """
    settings = dict(
        rows=rows, cols=cols, centre=centre, photo_crop=photo_crop,
        photo_px=photo_px, height_px=height_px, label_um=label_um,
        photo_window_px=photo_window_px,
    )
    _check_settings(**settings)
    photo = _check_inputs(photo, scan)

    t0 = time.perf_counter()
    with time_limit(timeout, f"gave up after {timeout} s: the scan file is probably "
                             "damaged (the .OPDx reader can hang instead of failing)"):
        sol = align_pair(
            photo, scan, rows, cols,
            centre=centre,
            photo_crop=photo_crop,
            photo_px=photo_px,
            height_px=height_px,
            label_um=label_um,
            photo_window_override_px=photo_window_px,
        )

    cells = tuple(_to_aligned(c) for c in sol.cells)
    n_usable = sum(c.usable for c in cells)
    if n_usable == 0:
        raise ValueError(f"{sol.hm.plate.name}: no usable cells produced")
    if check:
        problem = alignment_problem(sol)
        if problem:
            raise ValueError(problem + " Pass check=False to get the result anyway.")

    hm, cross = sol.hm, sol.cross
    quality = {
        "n_cells": n_usable,
        "n_complete": sum(c.complete for c in sol.cells),
        "scan_rmse_um": float(hm.fit.rmse),
        "photo_rmse_px": float(sol.photo.fit.rmse),
        "cross_rmse_um": float(cross.rmse_um),
        "cross_max_um": float(cross.max_um),
        "cross_median_um": float(np.median(cross.residuals_um)),
        "pitch_um": float(np.mean(hm.fit.pitch)),
        "tilt_pp_um": float(hm.tilt["tilt_pp_um"]),
        "tilt_fraction": float(hm.tilt["tilt_fraction"]),
        "um_per_px_x": float(cross.um_per_px[0]),
        "um_per_px_y": float(cross.um_per_px[1]),
        "photo_window_px": int(sol.window_px),
        "seconds": time.perf_counter() - t0,
    }
    return AlignedPlate(hm.plate.name, rows, cols, cells, quality, settings)


def align_cell(
    photo: str | Path | np.ndarray,
    scan: str | Path,
    row: int,
    col: int,
    **settings,
) -> AlignedCell:
    """Align one pad. Takes the same keyword settings as :func:`align_plate`.

    The grid is found from all the pads on the plate together, so this still
    solves the whole plate (a few seconds). For several cells of one plate,
    call :func:`align_plate` once and use :meth:`AlignedPlate.cell`.
    """
    _check_position(row, col, settings.get("rows", 8), settings.get("cols", 8))
    return align_plate(photo, scan, **settings).cell(row, col)


# ------------------------------------------------------------------ helpers --

def _to_aligned(c: Cell) -> AlignedCell:
    # Same conversion align-plates applies before writing its .npz.
    height = (None if c.height is None
              else np.nan_to_num(c.height, nan=0.0).astype(np.float32))
    return AlignedCell(
        plate=c.plate, row=c.row, col=c.col,
        photo=c.rgb, height=height,
        height_um=float(c.labels.get("h_max", np.nan)),
        height_p95_um=float(c.labels.get("h_p95", np.nan)),
        complete=bool(c.complete),
        overhang=float(c.overhang),
        photo_centred_on_pad=bool(c.labels.get("photo_centre_detected", 0.0)),
        scan_centred_on_pad=bool(c.labels.get("hm_centre_detected", 0.0)),
    )


def _is_int(v) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def _check_settings(*, rows, cols, centre, photo_crop, photo_px, height_px,
                    label_um, photo_window_px) -> None:
    """Reject bad settings before any slow work starts."""
    for name, v in (("rows", rows), ("cols", cols)):
        if not _is_int(v) or v < 2:
            raise ValueError(f"{name} must be a whole number of at least 2, got {v!r}")
    if centre not in ("detected", "lattice"):
        raise ValueError(f"centre must be 'detected' or 'lattice', got {centre!r}")
    if photo_crop not in ("sensor", "scan"):
        raise ValueError(f"photo_crop must be 'sensor' or 'scan', got {photo_crop!r}")
    for name, v in (("photo_px", photo_px), ("height_px", height_px)):
        if not _is_int(v) or v < 2:
            raise ValueError(f"{name} must be a whole number of at least 2, got {v!r}")
    if isinstance(label_um, bool) or not isinstance(label_um, (int, float, np.number)) \
            or not np.isfinite(label_um) or label_um <= 0:
        raise ValueError(f"label_um must be a positive number, got {label_um!r}")
    if photo_window_px is not None and (not _is_int(photo_window_px) or photo_window_px < 1):
        raise ValueError(
            f"photo_window_px must be None or a positive whole number, got {photo_window_px!r}"
        )


def _check_position(row, col, rows, cols) -> None:
    if not (_is_int(row) and 0 <= row < rows and _is_int(col) and 0 <= col < cols):
        raise ValueError(
            f"(row, col) must be within a {rows} x {cols} grid "
            f"(0..{rows - 1}, 0..{cols - 1}), got ({row!r}, {col!r})"
        )


def _check_inputs(photo, scan):
    """Fail fast on missing files or a malformed image array.

    Returns the photo ready for the pipeline: the path unchanged, or the array
    converted once to RGB uint8.
    """
    if isinstance(photo, np.ndarray):
        photo = to_rgb8(photo)
    elif not Path(photo).is_file():
        raise FileNotFoundError(f"photo not found: {photo}")
    if isinstance(scan, np.ndarray) or not Path(scan).is_file():
        what = "a path to an .OPDx file" if isinstance(scan, np.ndarray) else str(scan)
        raise FileNotFoundError(f"scan not found: {what}")
    return photo
