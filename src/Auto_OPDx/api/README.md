# `Auto_OPDx.api`: align a chip photo with its profilometer scan, from Python

## What it is

Two functions that match every pad in a microscope photo of a chip with the
same pad in the chip's profilometer scan (`.OPDx`), and hand back the matched
crops as NumPy arrays:

- **`align_plate(photo, scan)`** returns all 64 cells of the chip;
- **`align_cell(photo, scan, row, col)`** returns one cell.

They run the same steps, with the same defaults, as the `align-plates` command,
which does this for whole folders and writes files. Both go through one
function (`Auto_OPDx.alignment.dataset.align_pair`), and a test checks that
they produce identical numbers.

## Example

```python
from Auto_OPDx.api import align_plate, align_cell

plate = align_plate("chip.jpg", "chip.OPDx")
plate                            # AlignedPlate('chip', 64/64 cells, registration 7.9 um)

plate.heights_um                 # (8, 8) pad heights in µm, substrate tilt removed
plate.quality["cross_rmse_um"]   # photo-to-scan registration error, µm

c = plate.cell(3, 7)
c.photo                          # (96, 96, 3) uint8 photo crop, centred on the pad
c.height                         # (32, 32) float32 height crop, µm above the substrate
c.height_um                      # the pad's height, µm

# every usable cell stacked, e.g. as training pairs
photos, heights = plate.photo_crops, plate.height_crops    # (n, 96, 96, 3), (n, 32, 32)

# one pad only
one = align_cell("chip.jpg", "chip.OPDx", row=3, col=7)

# a photo already in memory, e.g. an all-in-focus composite built in Python
plate = align_plate(composite_rgb, "chip.OPDx")
```

## Inputs

| argument | what it accepts |
|---|---|
| `photo` | A file path (`.jpg`, `.bmp`, `.png`, `.tif`; 8-bit, 16-bit or floating point), **or** an image array of shape `(H, W)`, `(H, W, 3)` or `(H, W, 4)`, read as **RGB**. 16-bit and float images are scaled by their own 99.9th percentile, so a 12-bit image keeps its contrast. **The whole grid of pads must be in view.** |
| `scan` | The path to the chip's `.OPDx` file. |

The two file names don't have to match.

## What comes back

### `AlignedPlate`

| | |
|---|---|
| `name` | the scan's file name without its extension |
| `cell(row, col)` | one `AlignedCell` |
| `cells` | all `rows × cols` cells, row-major (row 0 first) |
| `heights_um` | `(rows, cols)` pad heights in µm; NaN where the scan has no data |
| `usable_cells` | the cells with both crops and a height; exactly what `align-plates` stores |
| `photo_crops`, `height_crops`, `row_col` | those cells stacked: `(n, 96, 96, 3)` uint8, `(n, 32, 32)` float32 µm, `(n, 2)` grid positions |
| `quality` | how well the chip aligned (below) |
| `settings` | the settings used |

### `AlignedCell`

| | |
|---|---|
| `row`, `col`, `name` | grid position; `name` is `<chip>_rRR_cCC`, the same cell names `align-plates` writes |
| `photo` | `(96, 96, 3)` uint8 RGB crop centred on the pad |
| `height` | `(32, 32)` float32 height crop in µm with the substrate tilt removed (0 = substrate), one grid pitch (~267 µm) wide |
| `height_um` | the pad's height: the highest point of the tilt-corrected scan within 110 µm of the pad centre, read from the raw scan samples |
| `height_p95_um` | the 95th percentile of the same window (less sensitive to one spike) |
| `complete`, `overhang` | whether both crops lie fully inside their images, and the fraction that doesn't |
| `photo_centred_on_pad`, `scan_centred_on_pad` | True where the crop is centred on the detected pad; False where no pad was found in that slot and the crop falls back to the grid's predicted position |

### `quality`

The keys are the same as the columns of the `summary.csv` that `align-plates`
writes, plus `cross_median_um`.

| key | meaning | typical chip |
|---|---|---|
| `n_cells` | usable cells | 64 |
| `cross_rmse_um` | photo-to-scan registration error over the matched pads (root mean square) | ~8 µm |
| `cross_median_um` | the median of the same errors; what the check tests | ~7 µm |
| `cross_max_um` | the worst matched pad | ~17 µm |
| `scan_rmse_um`, `photo_rmse_px` | how far the detected pads sit from each instrument's fitted grid | ~7 µm, ~2.5 px |
| `pitch_um` | pad spacing in the scan | ~265 µm |
| `tilt_pp_um`, `tilt_fraction` | the substrate tilt that was removed, and its share of the raw height range | ~21 µm, ~70% |
| `um_per_px_x`, `um_per_px_y` | the photo's scale from the registration | ~1.1, ~1.4 |
| `n_complete`, `photo_window_px`, `seconds` | cells fully inside both images, photo crop size in source pixels, time taken | |

## Settings

All of these are keyword arguments; the defaults match `align-plates`.

| setting | default | what it does |
|---|---|---|
| `rows`, `cols` | 8, 8 | grid size |
| `centre` | `"detected"` | centre crops on the detected pad, or on the fitted grid's prediction (`"lattice"`). Study 03: mean IoU 0.71 vs 0.63 in favour of `"detected"` |
| `photo_crop` | `"sensor"` | photo crops square in camera pixels (pads undistorted), or square in the scan's µm (`"scan"`); see study 04 |
| `photo_px`, `height_px` | 96, 32 | output size of each crop, in pixels |
| `label_um` | 110 | width of the window `height_um` is read from, in µm |
| `photo_window_px` | auto | source pixels per photo crop side (default: 95% of the tighter grid pitch) |
| `timeout` | 180 | give up after this many seconds, because the `.OPDx` reader can hang on a damaged file (macOS/Linux, main thread only) |
| `check` | `True` | refuse photos that cannot be aligned; see "Checks and limits" |

## How it works

1. **Scan:** read the `.OPDx` in micrometres, fit a plane to the bare
   substrate, and subtract it (the tilt was ~71% of the raw height range).
2. **Photo:** flatten the uneven lighting, then find the dark pads.
3. **Grid:** fit one 8×8 grid to all detected pads at once, in each image. It
   models spacing, rotation, shear and the gaps between quadrants, so dust is
   rejected and a missing pad is still placed.
4. **Registration:** an affine map from photo pixels to scan micrometres,
   fitted on the matched grid positions. No image matching is needed, because
   both grids are indexed by the same `(row, col)`.
5. **Crops:** each pair is centred on the detected pad in each image. The
   height is read from the raw scan samples, not from the resampled crop.

How good the pairing is, on 2,855 pads across 45 chips: mean IoU of the pad
outlines **0.767** against 0.728 for the previous crops, and a median pairing
error of **5.7 µm** against 8.3 µm on an independent check. See
`studies/03-alignment-iou` and `studies/05-iou-closer-to-1`.

## Checks and limits

- **The whole grid must be in the photo.** Every pad is found with the help of
  all the others, so a close-up that shows only part of the grid (for example
  a 10× view of a 3×3 block) cannot be aligned yet.
- **A result that is clearly not aligned is refused, not returned.** Without
  this, a close-up still came back as "64/64 cells", with every pair wrong.
  With `check=True` (the default), `align_plate` raises a `ValueError` that
  says what went wrong in either of two cases:

  | refused when | limit | the dataset's 69 chips | broken photos |
  |---|---|---|---|
  | the photo's pads don't fit a full grid | 10% of the pad spacing | 1.0–3.5% | close-ups and half-plates: 41–82% |
  | the median photo-to-scan error is too large | 10% of the pad spacing (~27 µm, about half a pad width) | 1.7–6.7% (~7 µm typical) | rotated 90°: 11%; one row of pads cut off: 15%; close-ups: 32% and up |

  `align-plates` applies the same check: a chip that fails is reported as
  FAILED, with the reason, and nothing is written for it (`--no-check` writes
  it anyway). Pass `check=False` here to get any result anyway, for example to
  inspect it.

  All 69 chips pass. One of them, **6-18-2025_P3**, used to fail (16%), and
  rightly. Its pads are unusually thin (~2–3.5 µm), so the scan detector's
  fixed 2 µm floor missed its faintest rows, and the grid put a phantom row in
  the gap between the quadrants: every pair above it was a row off. For a chip
  that thin, the detector now sets its floor from the chip's own substrate
  noise instead. P3 then finds all 64 pads and aligns at 7 µm like the others.
  The only other chip this touches, 10-22-2025_P4, moves from 8.0 to 7.8 µm,
  and none of the 45 chips in the IoU studies changes.
- **Some mistakes can't be detected.** Every chip has the same symmetric 8×8
  grid, so a **mirrored** photo, a photo **rotated 180°**, or a photo of a
  **different chip** registers with an ordinary error (7–8 µm) while pairing
  the wrong pads. Make sure the photo is the right chip and the same way round
  as the existing photos.
- **`align_cell` still solves the whole plate** (about 3 s), because the grid
  needs every pad. For several cells of one chip, call `align_plate` once.
- **Absolute photo scale:** the photo and the scan disagree about the grid's
  aspect ratio by ~4:3 (study 04). That doesn't affect the pairing or the
  heights, only absolute sizes measured in the photo.
- **Tested on** all 69 chips of 4× photos (2048×1536), and on enlarged and
  16-bit copies. It hasn't yet been tested on a real all-in-focus composite.

## Tests

`tests/test_api.py`:

- every bad setting, a missing file and a truncated scan raise a clear error
  before any slow work starts;
- image arrays (grey, RGBA, 12-bit, float) are converted correctly;
- the time limit works and is harmless off the main thread;
- on a real chip: identical numbers to the `.npz` that `align-plates` writes,
  every cell returned in order, `align_cell` equal to `align_plate`, a photo
  array equal to the file, and crop sizes that follow the settings;
- the check: a close-up and a rotated photo are refused, by both the functions
  and `align-plates`, and `check=False` returns the result anyway;
- the thin chip 6-18-2025_P3 finds all 64 pads and aligns.

`tests/test_dataset.py` tests the check's limits and the thin-chip noise floor
on made-up numbers, so they run without any data.

The real-chip tests (about 35 s) skip themselves when `data/` is absent.

```bash
MPLBACKEND=Agg ./.venv/bin/python -m pytest tests/test_api.py tests/test_dataset.py -q
```

## Files

```
src/Auto_OPDx/api/
├── __init__.py    exports align_plate, align_cell, AlignedPlate, AlignedCell
├── align.py       the two functions, the result classes, the input checks
└── README.md      this file
```

The work itself is in `src/Auto_OPDx/alignment/` (`dataset.align_pair` and
the modules it calls), which `align-plates` uses too.
