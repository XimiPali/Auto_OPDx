"""End-to-end construction of clean per-cell labels and crops.

Pipeline per plate::

    .OPDx  -> load (um)  -> fit background plane -> detrend
                         -> detect features      -> fit 8x8 lattice   (um)
    .jpg   -> load       -> flatten illumination -> detect features
                         -> fit 8x8 lattice                            (px)
             -> affine px->um from the 64 matched slots
             -> per-cell crops + labels

Design decisions worth knowing
------------------------------
*Labels come from native, un-interpolated data.* Interpolation smooths peaks,
and the label is a maximum, so resampling before labelling would bias it. The
cell *images* are resampled (they have to be, to have a fixed shape), but the
scalar labels are read straight off the native grid.

*Labels are plane-relative.* This is the fix for the position confound: raw
``z_max`` labels correlate with row index at r = +0.98, so they largely encode
where a cell sits. Subtracting the fitted substrate plane removes that.

*Crops are square in micrometres, not in pixels.* The photos are 2048x1536 but
cover a nearly square field, so pixel scale differs ~1.36x between axes.
A square pixel box is a non-square physical region.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from Auto_OPDx.alignment.lattice import (
    LatticeFit,
    assign_to_grid,
    detect_features,
    solve_lattice,
)
from Auto_OPDx.alignment.plate import Plate, detrend, load_plate
from Auto_OPDx.alignment.rgb import detect_rgb_features, load_rgb, to_rgb8

# Fraction of the 99th-percentile residual used as the feature threshold, with
# a floor so near-flat plates do not detect noise.
_FEATURE_FRAC = 0.30
_FEATURE_FLOOR_UM = 2.0

# A fixed 2 um floor is too high for an unusually thin plate. On 6-18-2025_P3
# (pads only ~2-3.5 um tall) the floor overrode every threshold in the search,
# the faintest rows (peaking at ~1.95 um) went undetected, no setting found a
# full grid, and the fallback fit 48 pads into 8 rows with a phantom row in the
# quadrant gap: every pair above it was a row off (median photo-to-scan error
# 42 um). For such a plate the search is repeated with a floor set from the
# plate's own substrate noise instead: this many robust standard deviations,
# and never below an absolute minimum far under any real pad.
_NOISE_FLOOR_SIGMAS = 5.0
_NOISE_FLOOR_MIN_UM = 0.1


@dataclass
class PlateSolution:
    """Everything derived from one plate's height map."""

    plate: Plate
    resid: np.ndarray
    tilt: dict[str, float]
    fit: LatticeFit
    centres: np.ndarray
    threshold_um: float


@dataclass
class PhotoSolution:
    """Everything derived from one plate's RGB photo."""

    img: np.ndarray
    response: np.ndarray
    fit: LatticeFit
    centres: np.ndarray


@dataclass
class CrossModal:
    """Affine map from photo pixels to height-map micrometres."""

    affine: np.ndarray           # (3, 2): [px_x, px_y, 1] @ affine -> (um_x, um_y)
    residuals_um: np.ndarray     # per-slot residual magnitude, um
    slots: np.ndarray            # (n,) slot ids contributing
    um_per_px: tuple[float, float]
    rotation_deg: float

    @property
    def rmse_um(self) -> float:
        return float(np.sqrt(np.mean(self.residuals_um ** 2))) if len(self.residuals_um) else float("nan")

    @property
    def max_um(self) -> float:
        return float(self.residuals_um.max()) if len(self.residuals_um) else float("nan")

    def to_um(self, px: np.ndarray) -> np.ndarray:
        px = np.atleast_2d(np.asarray(px, float))
        return np.c_[px, np.ones(len(px))] @ self.affine


@dataclass
class Cell:
    """One grid cell: matched RGB and height-map crops plus scalar labels."""

    plate: str
    row: int
    col: int
    slot: int
    rgb: np.ndarray | None
    height: np.ndarray | None
    labels: dict[str, float] = field(default_factory=dict)
    complete: bool = True
    overhang: float = 0.0

    @property
    def name(self) -> str:
        return f"{self.plate}_r{self.row:02d}_c{self.col:02d}"


# Detection quality is strongly non-monotonic in the threshold, so both
# modalities search a small parameter grid and keep the best fit. Selection is on
# residual PLUS slot coverage, never residual alone -- see LatticeFit.coverage:
# residual alone prefers a degenerate fit that hides a phantom row in the
# quadrant gap. No labels or ground truth are consulted either way.
_HM_SEARCH = tuple(
    (frac, area)
    for frac in (0.30, 0.20, 0.45, 0.12)
    for area in (6, 3, 15)
)
_RGB_SEARCH = tuple(
    (pct, frac)
    for pct in (90.0, 93.0, 85.0, 80.0, 96.0)
    for frac in (0.008, 0.003, 0.02)
)


def _score(fit: LatticeFit, centres: np.ndarray) -> float:
    """Coverage-penalised lattice quality; lower is better.

    Residual alone is not a safe selection criterion: the model can insert a
    phantom row inside the quadrant gap and drop a real row at the edge, which
    fits seven of eight rows tightly and so *wins* on RMSE while being wrong.
    See ``LatticeFit.coverage``.
    """
    return fit.quality(centres)


def solve_plate(path: str | Path, rows: int = 8, cols: int = 8) -> PlateSolution:
    """Load a height map, detrend it, and fit the lattice via parameter search."""
    plate = load_plate(path)
    resid, tilt = detrend(plate)
    p99 = float(np.percentile(resid, 99.0))

    best = _search_plate(plate, resid, p99, _FEATURE_FLOOR_UM, rows, cols)

    if best is None and _floor_set_every_threshold(p99):
        # A plate thinner than the fixed floor assumes: retry with a floor
        # from its own noise. Only reached when the fixed floor overrode every
        # setting AND none found a full grid, so no other plate changes
        # (on the 69-plate dataset: 6-18-2025_P3 and 10-22-2025_P4).
        best = _search_plate(plate, resid, p99, _noise_floor_um(resid), rows, cols)

    if best is None:
        # Nothing reached a full grid; fall back to the nominal settings so the
        # caller still gets a (possibly poor) answer rather than an exception.
        thr = max(_FEATURE_FLOOR_UM, p99 * _FEATURE_FRAC)
        centres, _ = detect_features(
            resid, plate.x, plate.y, threshold=thr, min_area_px=6
        )
        fit = solve_lattice(centres, rows, cols)
        best = (_score(fit, centres), fit, centres, thr)

    _, fit, centres, thr = best
    return PlateSolution(plate, resid, tilt, fit, centres, thr)


def _search_plate(
    plate: Plate, resid: np.ndarray, p99: float, floor_um: float, rows: int, cols: int
) -> tuple[float, LatticeFit, np.ndarray, float] | None:
    """Best lattice over the threshold/area search, or None if no setting
    detected a full grid's worth of features."""
    best: tuple[float, LatticeFit, np.ndarray, float] | None = None
    for frac, min_area in _HM_SEARCH:
        thr = max(floor_um, p99 * frac)
        centres, _ = detect_features(
            resid, plate.x, plate.y, threshold=thr, min_area_px=min_area
        )
        if len(centres) < rows * cols:
            continue
        try:
            fit = solve_lattice(centres, rows, cols)
        except (ValueError, np.linalg.LinAlgError):
            continue
        s = _score(fit, centres)
        if best is None or s < best[0]:
            best = (s, fit, centres, thr)
    return best


def _floor_set_every_threshold(p99: float) -> bool:
    """True if the fixed floor, not the plate's height, set every threshold."""
    return p99 * max(frac for frac, _ in _HM_SEARCH) <= _FEATURE_FLOOR_UM


def _noise_floor_um(resid: np.ndarray) -> float:
    """Detection floor from the substrate's own noise.

    Pads only ever stand *above* the substrate, so the lower tail of the
    detrended scan is pure substrate noise. For Gaussian noise the distance
    from the median down to the 15.87th percentile is one standard deviation;
    pads (a few percent of the samples, all in the upper tail) barely move it.
    A spread estimated over all samples would be inflated by pad edges and
    debris instead.
    """
    vals = resid[np.isfinite(resid)]
    sigma = float(np.median(vals) - np.percentile(vals, 15.87))
    return max(_NOISE_FLOOR_SIGMAS * sigma, _NOISE_FLOOR_MIN_UM)


def solve_photo(
    path: str | Path | np.ndarray, rows: int = 8, cols: int = 8
) -> PhotoSolution:
    """Load a photo, flatten illumination, and fit the lattice via search.

    ``path`` may also be an image array already in memory; see
    :func:`Auto_OPDx.alignment.rgb.to_rgb8` for what it accepts.
    """
    from Auto_OPDx.alignment.rgb import dark_feature_response, detect_at

    img = to_rgb8(path) if isinstance(path, np.ndarray) else load_rgb(path)
    dark, _ = dark_feature_response(img)

    best: tuple[float, LatticeFit, np.ndarray] | None = None
    for pct, frac in _RGB_SEARCH:
        centres, _ = detect_at(
            dark, rows, cols, percentile=pct, min_area_frac=frac
        )
        if len(centres) < rows * cols:
            continue
        try:
            fit = solve_lattice(centres, rows, cols)
        except (ValueError, np.linalg.LinAlgError):
            continue
        s = _score(fit, centres)
        if best is None or s < best[0]:
            best = (s, fit, centres)

    if best is None:
        centres, _, dark = detect_rgb_features(img, rows=rows, cols=cols)
        fit = solve_lattice(centres, rows, cols)
        best = (_score(fit, centres), fit, centres)

    _, fit, centres = best
    return PhotoSolution(img, dark, fit, centres)


def _slot_observations(fit: LatticeFit, cols: int) -> dict[int, np.ndarray]:
    """Map slot id -> the detected position assigned to it (inliers only)."""
    out: dict[int, np.ndarray] = {}
    for (r, c), obs, keep in zip(fit.rc, fit.observed, fit.inliers):
        if keep:
            out[int(r) * cols + int(c)] = obs
    return out


def fit_cross_modal(
    hm: PlateSolution, photo: PhotoSolution, cols: int = 8
) -> CrossModal:
    """Least-squares affine from photo pixels to height-map micrometres.

    Because both lattices are indexed by the same (row, col), correspondence is
    free -- no image feature matching is needed. Six parameters are fit from up
    to 64 point pairs.

    The reported residual uses the *detected* centroids on both sides, not the
    lattice predictions. Comparing predictions to predictions would flatter the
    result, since both are smooth models of the same grid; comparing detections
    includes the real detection noise of both modalities.
    """
    h_obs = _slot_observations(hm.fit, cols)
    r_obs = _slot_observations(photo.fit, cols)
    slots = np.array(sorted(set(h_obs) & set(r_obs)))
    if len(slots) < 3:
        raise ValueError(f"only {len(slots)} slots common to both modalities")

    src = np.array([r_obs[s] for s in slots])   # px
    dst = np.array([h_obs[s] for s in slots])   # um
    A = np.c_[src, np.ones(len(src))]
    affine, *_ = np.linalg.lstsq(A, dst, rcond=None)
    resid = np.linalg.norm(dst - A @ affine, axis=1)

    # Column 0 of `affine` maps px -> um_x; rows are the px_x / px_y inputs.
    sx = float(np.hypot(affine[0, 0], affine[0, 1]))   # um per px along image x
    sy = float(np.hypot(affine[1, 0], affine[1, 1]))   # um per px along image y
    rot = float(np.degrees(np.arctan2(affine[0, 1], affine[0, 0])))
    return CrossModal(affine, resid, slots, (sx, sy), rot)


def _crop_um(
    values: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    cx: float,
    cy: float,
    size_um: float,
    out_px: int,
) -> tuple[np.ndarray | None, bool, float]:
    """Crop a physically square window and resample to ``out_px`` square.

    Sample coordinates are clamped to the data bounds, so a window that
    overhangs the edge replicates the border rather than producing NaN or
    black. Border cells are still reported via the ``complete`` flag and the
    overhang fraction, so downstream code can drop them if it wants to.

    Returns
    -------
    crop, complete, overhang
        ``overhang`` is the fraction of the requested window that fell outside
        the data.
    """
    from scipy.interpolate import RegularGridInterpolator

    xs, ys, vals = x, y, values
    if xs[0] > xs[-1]:
        xs, vals = xs[::-1], vals[:, ::-1]
    if ys[0] > ys[-1]:
        ys, vals = ys[::-1], vals[::-1, :]

    half = size_um / 2.0
    gx = np.linspace(cx - half, cx + half, out_px)
    gy = np.linspace(cy - half, cy + half, out_px)
    outside = (
        (gx < xs[0]).sum() + (gx > xs[-1]).sum()
    ) / out_px + (
        (gy < ys[0]).sum() + (gy > ys[-1]).sum()
    ) / out_px
    overhang = float(min(outside, 1.0))
    complete = overhang == 0.0

    gx = np.clip(gx, xs[0], xs[-1])
    gy = np.clip(gy, ys[0], ys[-1])
    interp = RegularGridInterpolator(
        (ys, xs), vals, method="linear", bounds_error=False, fill_value=None
    )
    mesh_y, mesh_x = np.meshgrid(gy, gx, indexing="ij")
    crop = interp(np.stack([mesh_y.ravel(), mesh_x.ravel()], -1)).reshape(out_px, out_px)
    if not np.isfinite(crop).any():
        return None, False, overhang
    return crop, complete, overhang


def _native_labels(
    hm: PlateSolution, cx: float, cy: float, size_um: float
) -> dict[str, float]:
    """Scalar labels from the native, un-interpolated detrended grid.

    A plane, not a higher-order surface, is subtracted. Fitting a quadratic
    raises the label's correlation with row index (0.64 -> 0.79 on
    10-01-2025_P1) and a cubic overcorrects into the features themselves,
    producing physically impossible negative thicknesses. The background is
    genuinely planar; higher orders just start absorbing signal.
    """
    half = size_um / 2.0
    xi = np.where((hm.plate.x >= cx - half) & (hm.plate.x <= cx + half))[0]
    yi = np.where((hm.plate.y >= cy - half) & (hm.plate.y <= cy + half))[0]
    if xi.size == 0 or yi.size == 0:
        return {}
    patch = hm.resid[np.ix_(yi, xi)]
    patch = patch[np.isfinite(patch)]
    if patch.size == 0:
        return {}
    return {
        # h_max matches the deck's y_max definition, but plane-relative.
        "h_max": float(patch.max()),
        # p95 and the top-decile mean are robust alternatives: h_max is set by a
        # single pixel and so is sensitive to spikes.
        "h_p95": float(np.percentile(patch, 95)),
        "h_top10_mean": float(patch[patch >= np.percentile(patch, 90)].mean()),
        "h_mean": float(patch.mean()),
        "n_px": int(patch.size),
    }


def build_cells(
    hm: PlateSolution,
    photo: PhotoSolution | None,
    cross: CrossModal | None,
    rows: int = 8,
    cols: int = 8,
    cell_um: float | None = None,
    label_um: float | None = None,
    height_px: int = 32,
    rgb_px: int = 96,
    photo_square_px: int | None = None,
    centre: str = "detected",
) -> list[Cell]:
    """Extract all ``rows*cols`` cells for one plate.

    Parameters
    ----------
    centre
        Where each crop is centred. ``"detected"`` (default) uses the pad the
        detector found in that slot -- in each modality independently -- and
        falls back to the lattice prediction only for slots with no assigned
        detection (a missing pad, or one pruned as an outlier). ``"lattice"``
        uses the prediction for every cell, which the first release did.

        The lattice is a rigid model of where the pads *should* be; the pads
        are where they are. Study 03 scored the two by the overlap of the pad
        masks in the photo crop and the height crop: lattice-centred crops sit
        a median 7.4 um apart, detected-centred 2.5 um, and the mean IoU goes
        from 0.63 to 0.71. The lattice still does the work that matters -- it
        decides which detection belongs to which slot and rejects dust -- but
        once that is settled the detection is the better centre.
    cell_um
        Physical size of the image crops. Defaults to the fitted lattice pitch
        so crops tile the plate. Keeping the full pitch preserves surrounding
        context, which the results deck found to be genuine signal (tightening
        crops 40% dropped per-cell R^2 from 0.77 to 0.59).
    label_um
        Physical size of the window the scalar labels are read from. Defaults to
        ``cell_um``. ``h_max`` is insensitive to this (the peak sample is inside
        any window at least feature-sized), but ``h_p95`` and ``h_mean`` are
        not: a feature covers only ~12% of a full-pitch window, so percentile
        labels over the whole cell are mostly background. Set this near the
        feature size (~110 um) if you intend to use those.
    photo_square_px
        If given, cut the photo crop as a square of this many **pixels** rather
        than a square of ``cell_um`` micrometres.

        Which is right depends on an unresolved calibration question. Measured
        over all 69 plates: the pads are square in raw photo pixels (53.5 x 54.0,
        ratio 1.000) and the geometric-mean scale is 1.2501 um/px, matching the
        4x / 0.5x optics exactly -- so the camera's pixels really are square.
        But the photo and the scan disagree about the *grid's* aspect ratio
        (1.290 vs 0.979, a factor of 1.319 ~ 4:3), meaning one instrument's axis
        calibration is off. Cropping square in micrometres trusts the scan and
        stretches the photo; cropping square in pixels trusts the photo and
        leaves the pads undistorted. The latter is the safer default until the
        lab resolves which axis is wrong, so the CLI uses it.
    """
    if centre not in ("detected", "lattice"):
        raise ValueError(f"centre must be 'detected' or 'lattice', got {centre!r}")
    if cell_um is None:
        cell_um = float(np.mean(hm.fit.pitch))
    if label_um is None:
        label_um = cell_um

    hm_obs = _slot_observations(hm.fit, cols) if centre == "detected" else {}
    ph_obs = (_slot_observations(photo.fit, cols)
              if centre == "detected" and photo is not None else {})

    # Pre-compute the pixel-space transform once rather than per cell.
    px_of_um = None
    if photo is not None and cross is not None:
        M, t = cross.affine[:2], cross.affine[2]
        try:
            M_inv = np.linalg.inv(M.T)
        except np.linalg.LinAlgError:
            M_inv = None
        if M_inv is not None:
            px_of_um = lambda um: M_inv @ (np.asarray(um, float) - t)  # noqa: E731

    cells: list[Cell] = []
    for r in range(rows):
        for c in range(cols):
            slot = r * cols + c
            if slot in hm_obs:
                hx, hy = hm_obs[slot]
                hm_src = "detected"
            else:
                hx, hy = hm.fit.predict((r, c))[0]
                hm_src = "lattice"

            hcrop, hok, hover = _crop_um(
                hm.resid, hm.plate.x, hm.plate.y, hx, hy, cell_um, height_px
            )
            labels = _native_labels(hm, hx, hy, label_um)
            labels["hm_centre_detected"] = float(hm_src == "detected")

            rcrop, rok, rover = None, True, 0.0
            if px_of_um is not None:
                if slot in ph_obs:
                    px = np.asarray(ph_obs[slot], float)
                    labels["photo_centre_detected"] = 1.0
                else:
                    # no photo detection for this slot: place the photo crop
                    # where the registration says this height-map centre lands
                    px = px_of_um((hx, hy))
                    labels["photo_centre_detected"] = 0.0
                sx, sy = cross.um_per_px
                img = np.asarray(photo.img, float)
                if photo_square_px is not None:
                    # Pixel-square crop: index the photo in its own pixel units,
                    # so a square window stays square on the sensor and the pads
                    # are not stretched. See the docstring on the calibration
                    # question this sidesteps.
                    ix = np.arange(img.shape[1], dtype=float)
                    iy = np.arange(img.shape[0], dtype=float)
                    cx_s, cy_s = float(px[0]), float(px[1])
                    win = float(photo_square_px)
                else:
                    # Micrometre-square crop: scale pixel indices into um first.
                    ix = np.arange(img.shape[1], dtype=float) * sx
                    iy = np.arange(img.shape[0], dtype=float) * sy
                    cx_s, cy_s = px[0] * sx, px[1] * sy
                    win = cell_um
                chans = []
                for ch in range(img.shape[2]):
                    cc, ok, ov = _crop_um(
                        img[:, :, ch], ix, iy, cx_s, cy_s, win, rgb_px,
                    )
                    rok = rok and ok
                    rover = max(rover, ov)
                    if cc is None:
                        chans = []
                        break
                    chans.append(cc)
                if chans:
                    stacked = np.nan_to_num(np.stack(chans, -1), nan=0.0)
                    rcrop = np.clip(stacked, 0, 255).astype(np.uint8)

            cells.append(Cell(
                plate=hm.plate.name, row=r, col=c, slot=r * cols + c,
                rgb=rcrop, height=hcrop, labels=labels,
                complete=bool(hok and rok and hcrop is not None),
                overhang=float(max(hover, rover)),
            ))
    return cells


# Fraction of the tighter grid pitch used for the photo window. The photo's two
# pitches differ (~250 px by column, ~182 px by row), so sizing off the smaller
# one keeps a square window from reaching into the neighbouring cell.
_WINDOW_FRACTION = 0.95


def photo_window_px(photo_fit: LatticeFit, override: int | None = None) -> int:
    """Square photo window in pixels, sized off the tighter grid pitch."""
    if override:
        return int(override)
    pitch = min(photo_fit.pitch)
    if not np.isfinite(pitch) or pitch <= 0:
        return 160
    return max(16, int(round(pitch * _WINDOW_FRACTION)))


# Limits for alignment_problem(), both as a fraction of the pad spacing. Set
# from all 69 chips in the dataset and from deliberately broken photos:
#
# * RMS distance of the photo's detected pads from its fitted grid. The 69
#   chips: 0.010-0.035. Close-ups of part of the grid and half-plate photos:
#   0.41-0.82.
# * Median distance between each pad's photo position, mapped into the scan,
#   and its scan position. The 69 chips: 0.017-0.067. A photo rotated 90
#   degrees: 0.11; a photo with one row of pads cut off: 0.15; close-ups:
#   0.32 and up; 6-18-2025_P3 before the thin-plate fix in solve_plate: 0.159.
#   0.10 of the spacing is ~27 um, about half a pad's width.
MAX_PHOTO_GRID_ERROR = 0.10
MAX_PAIRING_ERROR = 0.10


@dataclass
class PairSolution:
    """One photo + scan pair, solved: both lattices, the registration, the cells."""

    hm: PlateSolution
    photo: PhotoSolution
    cross: CrossModal
    window_px: int          # photo window in source pixels; 0 = square in um
    cells: list[Cell]


def align_pair(
    photo: str | Path | np.ndarray,
    scan: str | Path,
    rows: int = 8,
    cols: int = 8,
    *,
    centre: str = "detected",
    photo_crop: str = "sensor",
    photo_px: int = 96,
    height_px: int = 32,
    label_um: float | None = 110.0,
    photo_window_override_px: int | None = None,
) -> PairSolution:
    """Run the whole per-plate pipeline on one photo and its scan.

    This is the single sequence both ``align-plates`` and
    :func:`Auto_OPDx.api.align_plate` run, so the two cannot drift apart.

    ``photo_crop="sensor"`` cuts each photo crop square in camera pixels (pads
    undistorted); ``"scan"`` cuts it square in the scan's micrometres. See the
    ``photo_square_px`` note in :func:`build_cells` for why these differ.
    """
    if photo_crop not in ("sensor", "scan"):
        raise ValueError(f"photo_crop must be 'sensor' or 'scan', got {photo_crop!r}")
    hm = solve_plate(scan, rows, cols)
    ph = solve_photo(photo, rows, cols)
    cross = fit_cross_modal(hm, ph, cols)
    window = (photo_window_px(ph.fit, photo_window_override_px)
              if photo_crop == "sensor" else 0)
    cells = build_cells(
        hm, ph, cross, rows, cols,
        label_um=label_um,
        height_px=height_px,
        rgb_px=photo_px,
        photo_square_px=window or None,
        centre=centre,
    )
    return PairSolution(hm, ph, cross, window, cells)


def alignment_problem(sol: PairSolution) -> str | None:
    """Why a solved pair is clearly not aligned, or None if it passes.

    Two tests (limits above): the photo's pads must form a full grid, and the
    photo and scan must agree to within about half a pad width (median over
    the matched pads, so a few damaged pads do not fail a good chip).

    Passing is necessary, not sufficient. Every chip has the same symmetric
    grid, so a mirrored photo, a photo rotated 180 degrees, or a photo of a
    *different* chip registers with an ordinary error and passes.
    """
    name = sol.hm.plate.name
    rows, cols = sol.photo.fit.rows, sol.photo.fit.cols

    photo_pitch = float(min(sol.photo.fit.pitch))
    grid_err = sol.photo.fit.rmse / photo_pitch if photo_pitch > 0 else np.inf
    if not grid_err <= MAX_PHOTO_GRID_ERROR:
        return (
            f"{name}: the pads in the photo do not form a full {rows} x {cols} "
            f"grid (grid-fit error {grid_err:.0%} of the pad spacing; the "
            f"dataset's chips are under 4%). Is the whole grid in view? Photos "
            f"that show only part of the grid are not supported."
        )

    pitch = float(np.mean(sol.hm.fit.pitch))
    median_um = float(np.median(sol.cross.residuals_um))
    if not median_um <= MAX_PAIRING_ERROR * pitch:
        return (
            f"{name}: the photo and the scan do not line up (median pad-to-pad "
            f"error {median_um:.0f} um, {median_um / pitch:.0%} of the pad "
            f"spacing; the dataset's chips are typically ~7 um). Check that "
            f"the photo shows this chip, shows the whole grid, and is not "
            f"rotated. A scan in which a whole row of pads was not detected "
            f"can also cause this."
        )
    return None
