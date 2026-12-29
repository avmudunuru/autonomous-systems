"""Audit the exported CSVs and compute matched landing results with stdlib Python.

New analysis for this repository. It uses only data/ by default. For original,
unsorted exports, pass --exports PATH to a directory containing the V1/V2 CSVs.
"""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re
from statistics import mean
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
LABELS = ("101", "202", "303")
REWARDS = {"baseline": "Standard PPO", "time": "Time penalty", "hover": "Hover bonus",
           "fixed": "Progress reward"}
CASES = {
    "nominal": "Nominal", "speed": "Vertical speed freeze", "height": "Altitude freeze",
    "bias": "Altitude bias", "reduced": "25% thrust loss", "engine": "50% thrust loss",
    "budget": "Fuel limit 40", "fuel": "Fuel limit 22", "wind": "Wind and turbulence",
    "gravity": "Low gravity", "kick": "Lateral impulse", "combined": "Combined faults",
}
SEEDS = set(range(60000, 60100))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(folder):
    # A controller ID is the complete run/<timestamp>-<mode>, not the mode alone.
    # Reference IDs recur across exports, so include version, scenario and seed.
    flights = {}
    run_labels = {}
    seen = set()
    for file in sorted(folder.rglob("*.csv")):
        match = re.search(r"(?<!\d)(101|202|303)(?!\d)", file.stem)
        if not match:
            continue
        content = file.read_bytes()
        if content in seen:
            continue
        with file.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"controller", "scenario", "on_pad", "seed"} <= set(reader.fieldnames or []):
                continue
            rows = list(reader)
        seen.add(content)
        local = {r["controller"] for r in rows if r["controller"].startswith("run/")}
        check(len(local) == 1, f"Expected one local pilot in {file}")
        run = local.pop()
        mode = run.rsplit("-", 1)[-1]
        check(mode in (*REWARDS, "robust"), f"Unknown pilot {run}")
        version = "v2" if mode == "robust" else "v1"
        check(run not in run_labels, f"Conflicting reports for {run}")
        run_labels[run] = match.group()
        case_list = set(CASES) if version == "v2" else {"nominal"}
        refs = ({"pid", "baseline", "observer", "raw", "robust"} if version == "v2"
                else {"random", *REWARDS})
        expected = {(c, s, i) for c in refs | {run} for s in case_list for i in SEEDS}
        for row in rows:
            key = (row["controller"], row["scenario"], int(row["seed"]))
            check(key in expected, f"Unexpected or duplicate trial {key} in {file}")
            expected.remove(key)
            check(row["on_pad"] == str(int(row["outcome"] == "On pad")),
                  f"Inconsistent outcome {key}")
            full_key = (version,) + key
            if full_key in flights:
                check(flights[full_key] == row, f"Conflicting data for {full_key}")
            else:
                flights[full_key] = row
        check(not expected, f"{file} is missing {len(expected)} trials")
    expected_runs = {(method, label) for label in LABELS for method in (*REWARDS, "robust")}
    actual_runs = {(run.rsplit("-", 1)[1], label) for run, label in run_labels.items()}
    check(actual_runs == expected_runs and len(run_labels) == len(expected_runs),
          "Expected 12 local V1 and three local V2 run IDs")
    return flights, run_labels


def summarize(flights, labels):
    grouped = defaultdict(list)
    for (version, controller, scenario, seed), row in flights.items():
        if controller not in labels:
            continue
        experiment = controller.rsplit("-", 1)[-1] if version == "v1" else scenario
        grouped[experiment, labels[controller]].append(row)
    results = {}
    for family, names in (("V1", REWARDS), ("V2", CASES)):
        print(f"\n{family}  |  On-pad landings by export label, then pooled results")
        print(f"{'Experiment':<23}   101  202  303    Total    Rate   Timeout   Mean s   Score   Shaped")
        for key, name in names.items():
            batches = [grouped[key, label] for label in LABELS]
            check(all(len(b) == 100 for b in batches), f"Incomplete batch for {name}")
            counts = [sum(int(r["on_pad"]) for r in b) for b in batches]
            rows = [r for b in batches for r in b]
            wins = sum(counts)
            timeouts = sum(r["outcome"] == "Time limit" for r in rows)
            seconds, score, shaped = (mean(float(r[k]) for r in rows)
                                      for k in ("seconds", "score", "training_score"))
            print(f"{name:<23} " + " ".join(f"{n:4}" for n in counts)
                  + f"  {wins:3}/300  {wins / len(rows):6.1%}  {timeouts:6}    "
                    f"{seconds:5.2f}  {score:6.1f}  {shaped:7.1f}")
            results[key] = wins
    return results


def paired_comparison(flights):
    # Compare only the reference pilots that use the very same baseline weights.
    # The 3 locally retrained V2 pilots have their own weights.
    print("\nMatched reference pilots, each scored on 100 vertical-speed freezes")
    counts = Counter()
    for seed in sorted(SEEDS):
        pair = tuple(int(flights["v2", who, "speed", seed]["on_pad"])
                     for who in ("baseline", "observer"))
        counts[pair] += 1
    print(f"Both on pad {counts[1, 1]}, observer alone {counts[0, 1]}, "
          f"baseline alone {counts[1, 0]}, neither {counts[0, 0]}")


def chart(wins, path):
    """Accessible, static, exact-count chart for GitHub. No plotting library."""
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="824" '
             'viewBox="0 0 1080 824" role="img" aria-labelledby="t d">',
             '<title id="t">On-pad landings in 12 simulated scenarios</title>',
             '<desc id="d">' + escape(". ".join(f"{n} {wins[k]} of 300"
                                                 for k, n in CASES.items())) + '</desc>',
             '<rect width="1080" height="824" fill="#f6f8f9"/>',
             '<g font-family="DejaVu Sans,Arial,sans-serif" fill="#172e42">']

    def text(x, y, label, size=21, color="#172e42", weight=400, anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                     f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    text(48, 48, "LANDING LAB    /    V2", 17, "#006b66", 700)
    text(48, 96, "How often did the lander reach the pad?", 35, weight=700)
    text(48, 135, "Three retrained pilots with the observer. Each flew the same 100 starts per scenario.",
         20, "#465d71")
    for n in (0, 100, 200, 300):
        x = 338 + 1.8 * n
        text(x, 184, n, 17, "#516a7b", anchor="middle")
        parts.append(f'<path d="M{x} 196V748" stroke="#cedae1" stroke-width="1"/>')
    for i, (key, label) in enumerate(CASES.items()):
        y, n = 222 + 46 * i, wins[key]
        highlight = key in ("reduced", "engine")
        color = "#ae4720" if highlight else "#007870"
        text(48, y + 7, label, 21, weight=700 if highlight else 400)
        parts.append(f'<rect x="338" y="{y-9}" width="{n * 1.8:.1f}" height="18" fill="{color}"/>')
        text(1022, y + 7, f"{n} / 300", 21, color, 700, "end")
    text(48, 793, "Counts include only local runs. Each landing required a full stop inside the pad.",
         18, "#465d71")
    parts.append("</g></svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, default=ROOT / "data")
    parser.add_argument("--chart", type=Path, help="Write the 12-scenario SVG chart")
    args = parser.parse_args()
    records, runs = load(args.exports)
    totals = Counter(v for v, c, _, _ in records if c in runs)
    print(f"{len(runs)} local runs  |  V1 {totals['v1']:,}  +  V2 {totals['v2']:,}  "
          f"=  {sum(totals.values()):,} local flights")
    print(f"{len(records) - sum(totals.values()):,} unique reference flights excluded from that total")
    summary = summarize(records, runs)
    paired_comparison(records)
    if args.chart:
        chart(summary, args.chart)
