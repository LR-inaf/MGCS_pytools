"""Regenerate the golden files of the photometric membership pipeline.

Run from the repository root::

    uv run python tests/make_golden.py

Only regenerate the files when a change of the pipeline output is intentional, and
explain the change in the commit message.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from golden_scenarios import GOLDEN_DIR, OUTPUT_COLUMNS, SCENARIOS, golden_path, run_scenario


def main() -> None:
    """Run every scenario and store its output as a compressed ``.npz`` file."""
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for scenario in SCENARIOS:
        out = run_scenario(scenario)
        arrays = {col: out[col].to_numpy(dtype=float) for col in OUTPUT_COLUMNS}
        np.savez_compressed(golden_path(scenario), index=out.index.to_numpy(), **arrays)
        print(f"{scenario.name}: {len(out)} stars -> {golden_path(scenario)}")


if __name__ == "__main__":
    main()
