"""Check reported energy comparisons and display the published coverage values.

New repository utility. Source data come from the paper's abstract and Tables
1–5. The energy proxy itself needs original timing logs and power assumptions.
"""
import argparse
import csv
import json
import math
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


def capture_bytes(folder, method, count):
    """Return None for incomplete output. Only count the collector's own files."""
    if count <= 0:
        return None
    if method == "depth_semantic":
        depth = list((folder / "depth").glob("depth_*.npy"))
        sem = list((folder / "semantic").glob("sem_*.npy"))
        pose = folder / "poses.txt"
        if len(depth) != count or len(sem) != count or not pose.is_file():
            return None
        if {p.stem[6:] for p in depth} != {p.stem[4:] for p in sem}:
            return None
        files = depth + sem + [pose]
    else:
        path = folder if method == "lidar_only" else folder / "frames"
        files = list(path.glob("frame_*.npz"))
        if len(files) != count:
            return None
    return sum(p.stat().st_size for p in files)


def audit(path):
    """Review one original run without modifying its log or sensor data."""
    data = json.loads(path.read_text(encoding="utf-8"))
    method = data["run_type"]
    if method not in {"lidar_only", "depth_semantic", "fusion_always_on", "fusion_dynamic_switch"}:
        raise ValueError("Unknown recording method")
    wall, ref = data["wall_time_s"], data["energy_norm_w"]
    if not (wall > 0 and ref > 0):
        raise ValueError("Wall time and reference power must be positive")
    sensor_j = sum(power * data["on_time_s"].get(key, 0)
                   for key, power in data["sensor_power_watts"].items())
    cpu_j = data["cpu_watts_equiv"] * data["cpu_time_s"]
    score = (sensor_j + cpu_j) / (ref * wall)
    recorded = data["D1_energy_cost_score"]
    print(f"{method}   {wall:.3f} s   {ref:g} W reference")
    print(f"D1 from log {recorded:.6f}   Recalculated D1 {score:.6f}")
    if not math.isclose(recorded, score, rel_tol=1e-8, abs_tol=1e-9):
        raise ValueError("D1 differs from the score implied by the logged values")
    size = capture_bytes(path.parent, method, data["frames_saved"])
    if size is None:
        print("File rate unavailable. Keep the complete frame set beside the log.")
        return
    print(f"Recorded files counted once   {size / wall:,.2f} B/s   {8 * size / wall:,.2f} bit/s")
    if size:
        print(f"Logged bytes divided by file sizes   {data['bytes_written']['total'] / size:.3f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Check one energy collector's run_metrics.json and saved files")
    args = parser.parse_args()
    if args.run:
        try:
            audit(args.run)
        except (KeyError, ValueError, OSError, TypeError) as exc:
            parser.error(f"Could not verify {args.run} ({exc})")
        return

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
    print("\nReported coverage from Table 5")
    coverage = {}
    for method in METHODS:
        coverage[method] = Decimal(mapping[method,]["free_space_coverage_pct"])
        if not 0 <= coverage[method] <= 100:
            raise ValueError("Coverage is out of range")
        print(f"{method:<22}{coverage[method]:>8.3f}%")
    print("The archived programs use different coverage rules. "
          "A direct comparison needs a shared rule and grid.")


if __name__ == "__main__":
    main()
