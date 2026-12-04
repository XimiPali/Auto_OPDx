# Auto_OPDx

Tools for measuring the thickness of polymer pads on a chip, from profilometer
scans (`.OPDx`) and microscope photos.

This repository has two parts:

1. **The original tool** by [cjeong1021](https://github.com/cjeong1021/Auto_OPDx):
   a GUI that reads `.OPDx` scans and fluorescence images and exports per-pad
   measurements. Documented in [Original tool](#original-tool) below, unchanged.
2. **This fork's work** (Qazim Pali, CCNY Data Science & Engineering capstone,
   fall 2026): **automatic alignment of microscope photos with profilometer
   scans**, so that each pad in the photo is paired with the same pad in the
   scan. Documented here.

---

## The problem

A materials lab prints **64 polymer pads in an 8×8 grid** on a silicon chip,
each pad a different chemical formulation, and needs to know how thick every
pad came out. Today that is measured with a **stylus profilometer**, a needle
dragged across the chip. It is accurate to a micrometre, but it takes 30–40
minutes per chip in a clean room, and the needle can damage the pads.

The long-term goal is to measure thickness with the microscope instead. Building
and checking any such method needs **pairs**: a photo crop of each pad together
with the height-map crop of *the same pad*. The two instruments do not line up
on their own. They differ in scale, rotation and resolution, and the
profilometer records a line only every ~30 µm across the chip. So the pairs
have to be matched, and that matching is what this fork builds.

```
photo of the chip  ──┐
                     ├──►  align  ──►  64 matched pairs: photo crop + height crop + height (µm)
.OPDx height scan  ──┘
```

**Words used here.** A *chip* is one silicon sample carrying 64 printed
*pads*; the code and file names call a chip a *plate*. A *cell* is one of the
64 grid positions, and each holds one pad. *Registration* is the map that
takes a position in the photo (pixels) to the same position in the scan
(micrometres, µm).

## What it does

For each chip, the tool:

1. **reads the scan in micrometres and removes the substrate tilt** with a
   fitted plane (the tilt was ~71% of the raw height range);
2. **finds the pads in both images**: dark pads on a bright substrate in the
   photo, after flattening the uneven lighting, and raised pads in the scan;
3. **fits one 8×8 grid to all 64 pads at once** in each image, so dust is not
   mistaken for a pad and a faint pad is not missed;
4. **registers the photo to the scan** with an affine map fitted on the 64
   matched grid positions (median error 8 µm, about 3% of the pad spacing);
5. **cuts each pair centred on the detected pad**, and reads the pad's height
   from the raw scan samples.

It comes in two forms, which run the same code:

| | use it when | what you get |
|---|---|---|
| `align-plates` | you have folders of photos and scans | one `.npz` per chip, a QC image, `summary.csv`, `cells.csv` |
| [`Auto_OPDx.api`](src/Auto_OPDx/api/README.md) | you want the arrays in Python | `align_plate(photo, scan)` and `align_cell(photo, scan, row, col)` |

Both forms refuse a result that is clearly not aligned, for example a
close-up photo that shows only part of the grid, rather than returning wrong
pairs. The limits come from all 69 chips in the dataset, which all pass; see
the [api README](src/Auto_OPDx/api/README.md#checks-and-limits).

## Results

The *previous crops* are the ones the project used before this work: each pad
was found on its own, one rotation was applied to the whole chip, and the
crops were cut out in pixels. The comparison below uses the 45 chips (2,855
pads) that the previous crops cover. Both methods are scored the same way; the
only difference is where each one puts its crops.

| | previous crops | this tool |
|---|---|---|
| mean IoU of the pad outlines (study 03) | 0.669 | **0.709** |
| mean IoU, improved measurement (study 05) | 0.728 | **0.767** |
| pads the crop missed entirely | 59 | **0** |
| chips where the tool scores higher | — | **38 of 45** |
| photo-to-scan pairing error, median (independent check) | 8.3 µm | **5.7 µm** |
| pairs more than 20 µm apart | 15.3% | **1.6%** |
| chips covered | 53 scans / 60 photos | **69 / 69** |

- **IoU** (intersection over union) works like this: trace the pad in the photo
  crop and in the height crop, lay one tracing on the other, and divide the
  overlap by the total area covered. 1 means a perfect match.
- **Why it isn't 1:** the two instruments draw a pad differently. The
  profilometer's lines are ~30 µm apart across a ~53 µm pad, and each
  instrument's estimate of a pad's size is noisy. Study 05 rebuilds the scan
  pad from its lines and accounts for the rest.
- **The independent check** does not use the outlines at all. It predicts each
  pad's position in the scan from the *other* pads and measures the miss. A
  per-pad "second pass" raised mean IoU to 0.816 but made this check worse
  (5.7 → 6.3 µm), so it is not used.
- **How high it can go:** about 0.79 with a labelled per-chip size
  calibration, and about 0.85 with scans at 10–15 µm line spacing. About 0.9
  is the ceiling with today's photos; going further needs sharper
  (10×, all-in-focus) photos.

An earlier finding (studies 01–02): the previous per-pad *height labels* were
mostly substrate tilt. A cell's label correlated with its row at r = +0.98, and
the row and column alone predicted it with R² 0.95. The heights this tool
reports have the tilt removed.

## Quick start

It needs Python **3.12**; 3.14 has no wheels for numpy, OpenCV or PyQt5.

```bash
uv venv --python 3.12
uv pip install -e .
uv pip install pytest            # for the tests

# The scans and photos are not in this repository; they come from the CUNY
# Advanced Science Research Center (ASRC). The code expects them here:
#   data/opdx/*.OPDx    data/rgb/img/*.{jpg,bmp}    data/metadata/*.json
```

**A folder of chips:**

```bash
align-plates --images data/rgb/img --labels data/opdx --out aligned/
```

**One chip, from Python:**

```python
from Auto_OPDx.api import align_plate

plate = align_plate("data/rgb/img/9-24-2025_P6.jpg", "data/opdx/9-24-2025_P6.OPDx")
plate                      # AlignedPlate('9-24-2025_P6', 64/64 cells, registration 7.9 um)
plate.heights_um           # 8×8 pad heights, µm
plate.cell(3, 7).photo     # 96×96 RGB photo crop
plate.cell(3, 7).height    # 32×32 height crop, µm
```

**Tests:** `uv run python -m pytest tests -q`. The tests that need a real chip
skip themselves when `data/` is absent.

## Where to find what

```
Auto_OPDx/
├── README.md                 this page
├── src/Auto_OPDx/
│   ├── api/                  Python functions align_plate, align_cell          → api/README.md
│   ├── alignment/            the library behind both forms
│   │   ├── plate.py            load .OPDx → µm · fit the substrate plane · detrend
│   │   ├── rgb.py              find the pads in the photo
│   │   ├── lattice.py          fit ONE 8×8 grid to all detected pads
│   │   ├── dataset.py          register photo ↔ scan · cut crops · read heights · alignment check
│   │   └── cli.py              the align-plates command
│   └── other .py files       the original tool, unchanged
├── tests/                    test_lattice.py   the grid solver, on synthetic grids
│                             test_cli.py       align-plates: file pairing, options, failures
│                             test_rgb.py       photo loading at any size and bit depth
│                             test_api.py       the Python functions, on a real chip
│                             test_dataset.py   the alignment check and very thin chips
├── studies/                  five write-ups (01–05), each with README, results/, figures/  → studies/README.md
├── scripts/                  reproduces study 01, numbered in run order          → scripts/README.md
├── main.py, entry.py, *.ipynb, requirements.txt, uv.lock    the original tool
└── data/, aligned/           not in this repository: scans, photos, tool output
```

**Reading order for a newcomer:** this page, then
[studies/README.md](studies/README.md), then study 03 (the main result) and
study 05 (how far it can go). To use the tool, read
[src/Auto_OPDx/api/README.md](src/Auto_OPDx/api/README.md).

## Studies

| | Study | Question | Answer |
|---|---|---|---|
| 01 | [Label alignment](studies/01-label-alignment/README.md) | Were the old height labels built correctly? | No: 71% of each label was substrate tilt. Rebuilt for all 69 chips. |
| 02 | [Thickness-signal audit](studies/02-thickness-signal-audit/README.md) | Is the weak photo → height result an artifact? | No. About half of the model's skill came from reading where a pad sits on the chip; ρ ≈ 0.20 of real signal remains. |
| 03 | [Alignment IoU](studies/03-alignment-iou/README.md) | Is the new alignment measurably better? | Yes: mean IoU 0.669 → 0.709, missed pads 59 → 0, better on 38 of 45 chips. |
| 04 | [Instrument checks](studies/04-instrument-checks/README.md) | Do the open instrument questions affect the alignment? | The ~4:3 scale disagreement between photo and scan does not affect alignment or IoU, only absolute sizes. Detection works on larger and 16-bit images. |
| 05 | [IoU closer to 1](studies/05-iou-closer-to-1/README.md) | What keeps IoU below 1, and what can honestly be fixed? | Rebuilding each scan pad from its lines: 0.767 vs 0.728. Independent pairing error 5.7 vs 8.3 µm. |

## Status

- ✅ `align-plates`: 69/69 chips, 4,416 pads, about 3–4 s per chip
- ✅ Python functions (`Auto_OPDx.api`), with tests
- ✅ Alignment measured (studies 03 and 05) and checked independently
- ✅ Fixed: **6-18-2025_P3**, an unusually thin chip (pads ~2–3.5 µm). The
  scan detector's fixed 2 µm minimum missed its faintest rows, so the grid
  placed an extra row in the empty gap between the grid's two halves, and the
  pairs above it were a row off (median error 42 µm). For a chip this thin,
  the minimum now comes from the chip's own measurement noise, and P3 aligns
  at 7 µm. It is not one of the 45 chips in the IoU studies, and none of those
  45 changes.
- ⬜ Test on the first all-in-focus images from the new imaging setup
- ⬜ Close-up photos that show only part of the grid (not supported yet)
- ⬜ Scans at 10–15 µm line spacing, to measure the real gain

---

## Original tool

*Documentation for the GUI and notebooks as written by the original author,
unchanged.*

**Auto_OPDx** is a Python-based tool designed for the automated processing and
analysis of profilometry data (OPDx files). It provides both a graphical user
interface (GUI) for interactive data visualization and a Jupyter Notebook
interface for flexible, document-based analysis.

### Features

* **OPDx Parsing:** Native support for loading and extracting surface data from OPDx files.
* **Interactive Visualization:** Integrated Matplotlib plotting within a Qt-based GUI to inspect surface profiles instantly.
* **Automated Export:** Seamlessly transition from raw data to structured CSV files for downstream analysis.

### Installation

#### Prerequisites
* **Python 3.10+**
* It is highly recommended to use [uv](https://github.com/astral-sh/uv) for the fastest and most reliable dependency management.
* Or you can use pip.

#### Installing with pip
1.  **Clone the repository and navigate into it:**
    ```
    git clone https://github.com/cjeong1021/Auto_OPDx.git

    cd Auto_OPDx
    ```
2.  **Create and activate a virtual environment:**
    ```
    python -m venv .venv
    source .venv/bin/activate
    ```
3.  **Install:**
    ```
    pip install -e .
    ```

#### Installing with `uv`
[uv](https://github.com/astral-sh/uv) handles virtual environments and dependencies automatically based on the `pyproject.toml` file.

1.  **Clone the repository and navigate into it:**
    ```
    git clone https://github.com/cjeong1021/Auto_OPDx.git

    cd Auto_OPDx
    ```
2.  **Sync dependencies:**
    This command creates a virtual environment and installs all necessary packages in one step.
    ```
    uv sync
    ```

### Usage

#### Running the GUI
Run the application in your virtual environment:
```
auto-opdx
```

#### Running Jupyter Notebook
An interactive Jupyter Notebook is also provided for better visualization. You can run the Jupyter Notebook in the virtual environment:

1.  Launching Server
```bash
jupyter lab
```
This will open a web browser where you can open `profilometryheights_notebook.ipynb`. Ensure all OPDx files are in the same directory and complete the initial prompt asking for the file name and grid rows/cols.

