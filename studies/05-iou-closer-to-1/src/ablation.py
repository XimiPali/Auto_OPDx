"""Ablation of the final recipe: switch off one technique at a time and measure the drop.

The progression in run_study.py adds the techniques one by one, so each gain depends on the
order. Here every technique is removed from the *finished* recipe instead, with all the others
kept, so the drop is what that technique is worth on its own. Two pairs are also removed together
to see whether techniques overlap. Same plates and scoring as run_study.py.

    .venv/bin/python studies/05-iou-closer-to-1/src/ablation.py      # ~2 min, writes results/ablation.csv
"""

from __future__ import annotations

import csv
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lib05 as L5  # noqa: E402
from run_study import BASE, FINAL  # noqa: E402

RESULTS = L5.STUDY / "results"

# each technique's switches, set back to the study-03 defaults
OFF = {
    "finer_grid": dict(grid=BASE.grid),
    "cleanup": dict(closing_um=BASE.closing_um, opening_um=BASE.opening_um),
    "scan_from_traces": dict(scan_model=BASE.scan_model, model_shape=BASE.model_shape),
    "centre_threshold": dict(peak_region=BASE.peak_region, peak_median_um=BASE.peak_median_um),
    "broken_rims": dict(photo_hull=BASE.photo_hull, hull_below_solidity=BASE.hull_below_solidity),
}
PAIRS = [("centre_threshold", "broken_rims"), ("cleanup", "broken_rims")]


def main() -> None:
    t0 = time.time()
    removed = {FINAL.name: ""}
    configs = [FINAL]
    for k, v in OFF.items():
        configs.append(replace(FINAL, name=f"no_{k}", **v))
        removed[f"no_{k}"] = k
    for a, b in PAIRS:
        configs.append(replace(FINAL, name=f"no_{a}+{b}", **OFF[a], **OFF[b]))
        removed[f"no_{a}+{b}"] = f"{a}+{b}"
    stems = L5.L.comparable_plates()
    L5.ensure_cache(stems)
    outs = L5.run(stems, configs)
    full = {m: L5.summarise(outs, FINAL.name, m) for m in ("old", "new")}
    rows = []
    for c in configs:
        so, sn = L5.summarise(outs, c.name, "old"), L5.summarise(outs, c.name, "new")
        rows.append({"recipe": c.name, "removed": removed[c.name], "cells": sn["cells"],
                     "previous_mean_iou": so["mean_iou"], "new_mean_iou": sn["mean_iou"],
                     "change_previous": so["mean_iou"] - full["old"]["mean_iou"],
                     "change_new": sn["mean_iou"] - full["new"]["mean_iou"],
                     "new_frac_below_0p5": sn["frac_below_0p5"]})
    with (RESULTS / "ablation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(stems)} plates, {len(configs)} recipes in {time.time() - t0:.0f}s -> results/ablation.csv")
    for r in rows:
        print(f"  {r['recipe']:34s} ours {r['new_mean_iou']:.3f} ({r['change_new']:+.3f})   "
              f"previous {r['previous_mean_iou']:.3f} ({r['change_previous']:+.3f})")


if __name__ == "__main__":
    main()
