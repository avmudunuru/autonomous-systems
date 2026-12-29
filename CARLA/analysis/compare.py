"""Recalculate differences between reported aggregates, without running CARLA.

New repository utility. Source data come from the paper's abstract and Tables
1–5. The energy proxy itself needs original timing logs and power assumptions.
"""
import csv
from decimal import Decimal
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
METHODS = ("lidar", "depth_semantic", "continuous_fusion", "switching")
WEATHER = ("sunny", "cloudy", "rainy", "shuffling")


def indexed_table(filename, fields, keys):
    with (DATA / filename).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    table = {tuple(r[k] for k in fields): r for r in rows}
    if set(table) != set(keys) or len(rows) != len(table):
        raise ValueError(f"Missing, extra or duplicate entries in {filename}")
    return table


def main():
    energy = indexed_table("energy.csv", ["method", "weather"],
                           [(m, w) for m in METHODS for w in WEATHER])
    mapping = indexed_table("mapping.csv", ["method"], [(m,) for m in METHODS])
    print("Normalized energy cost (dimensionless)")
    print(f"{'Condition':<14}{'Continuous':>13}{'Switching':>13}{'Reduction':>13}")
    for w in WEATHER:
        base, switched = (Decimal(energy[m, w]["normalized_cost"])
                          for m in ("continuous_fusion", "switching"))
        if not (base > 0 and switched >= 0):
            raise ValueError("Energy cost is out of range")
        savings = 100 * (base - switched) / base
        print(f"{w:<14}{base:>13}{switched:>13}{savings:>12.2f}%")
    print("\nMap comparison from Table 5")
    coverage = {}
    for method in METHODS:
        coverage[method] = Decimal(mapping[method,]["free_space_coverage_pct"])
        if not 0 <= coverage[method] <= 100:
            raise ValueError("Coverage is out of range")
        print(f"{method:<22}{coverage[method]:>8.3f}%")
    change = coverage["switching"] - coverage["continuous_fusion"]
    print(f"Switching minus continuous fusion: {change:+.3f} percentage points")


if __name__ == "__main__":
    main()
