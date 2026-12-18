"""Collision-model comparison (BGK / TRT / regularized) from ``results/collision/``.

Producer: the collision comparison runs (Task 6). Per case they write a record
``collision-<case>-<stamp>.json`` whose ``results`` hold ``case``, ``metrics``
({metric: {model: value}}) and ``details`` ({model: {...}}), and one shared
long table ``comparison.csv`` (``case, metric, model, value``).

Two kinds of case, drawn in separate panels because "better" points opposite
ways:

* stability (``details.<model>`` has ``energy``, ``times`` in steps,
  ``steps_per_tc`` and ``diverged_at``: the step of divergence or null): the
  kinetic-energy history E / E0 against t / t_c up to the end or divergence.
  Higher survival is better; a diverged run ends in a marker, never an empty row.
* accuracy (every other case): error-like metrics (lower is better) of models
  that all ran to the end.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import data_misc as misc
import numpy as np

MODEL_ORDER = ("bgk", "trt", "regularized")


def _curve(detail: dict) -> dict:
    energy = np.asarray(detail["energy"], dtype=float)
    per_tc = float(detail["steps_per_tc"])
    diverged = detail.get("diverged_at")
    return {
        "t": np.asarray(detail["times"], dtype=float) / per_tc,
        "e": energy / energy[0],
        "diverged_at": math.nan if diverged is None else float(diverged),
        "diverged_tc": math.nan if diverged is None else float(diverged) / per_tc,
    }


def stability_cases(directory: Path) -> list[dict]:
    """Energy histories of the cases whose records carry them (newest record per case)."""
    newest: dict[str, dict] = {}
    for path in sorted(Path(directory).glob("collision-*.json")):
        results = json.loads(path.read_text()).get("results", {})
        details = results.get("details", {})
        if details and all("energy" in d for d in details.values()):
            newest[results["case"]] = details  # later (newer) stamps overwrite
    cases = []
    for case, details in newest.items():
        models = [m for m in MODEL_ORDER if m in details] + sorted(set(details) - set(MODEL_ORDER))
        cases.append({"case": case, "models": models,
                      "curves": {m: _curve(details[m]) for m in models}})  # fmt: skip
    return cases


def accuracy_table(csv_path: Path, stability: list[dict]) -> dict:
    """``long_table`` of the CSV without the stability cases (their rows mix directions)."""
    table = misc.long_table(csv_path, "model", MODEL_ORDER)
    skip = {c["case"] for c in stability}
    keep = [i for i, c in enumerate(table["cases"]) if c not in skip]
    return {
        "cases": [table["cases"][i] for i in keep],
        "metrics": [table["metrics"][i] for i in keep],
        "groups": table["groups"],
        "values": table["values"][keep],
    }
