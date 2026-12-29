"""Paired flights on identical seeds. All headline scores are Gymnasium rewards."""

import argparse
import csv
import json
from datetime import datetime
from statistics import fmean
from pathlib import Path
from dataclasses import asdict
from common.flight import ROOT, catalog, fly, pilot, V1_NAMES, V2_NAMES


def summarize(rows, case):
    n = len(rows)
    mean = lambda k: round(fmean(r[k] for r in rows), 3)
    contact = [r["contact_speed"] for r in rows if r["contact_speed"] is not None]
    return dict(
        scenario=case,
        controller=rows[0]["controller"],
        count=n,
        landings=sum(r["on_pad"] for r in rows),
        rested=sum(r["rested"] for r in rows),
        timeouts=sum(r["outcome"] == "Time limit" for r in rows),
        pad_rate=round(sum(r["on_pad"] for r in rows) * 100 / n, 2),
        score=mean("score"),
        training_score=mean("training_score"),
        seconds=mean("seconds"),
        fuel=mean("fuel"),
        offset=mean("offset"),
        contacts=len(contact),
        contact_speed=round(fmean(contact), 3) if contact else None,
        sensor_exposed=sum(r["fault_frames"] > 0 for r in rows),
    )


def run_suite(version, names, cases, start, trials, out=None, progress=None, workers=1):
    if (
        not names
        or not cases
        or not 1 <= trials <= 10000
        or start < 0
        or start + trials > 2**31
    ):
        raise ValueError("Check pilot, scenario, seed and flight count.")
    if version == "v1" and cases != {"nominal": None}:
        raise ValueError("V1 runs the stock simulator only.")
    allowed = set(catalog(version))
    if version == "v1":
        from v1.rewards import MODES

        allowed.update("repeat/" + m for m in MODES)
    if not all(k in allowed for k in names):
        raise ValueError("Unknown pilot")
    if out is None:
        out = ROOT / "reports" / version / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    settings = dict(
        version=version,
        pilots=names,
        first_seed=start,
        trials=trials,
        scenarios={k: asdict(c) if c else {} for k, c in cases.items()},
    )
    (out / "experiment.json").write_text(json.dumps(settings, indent=2))
    total = len(cases) * trials * len(names)
    completed = 0
    summary = []
    pool = None
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        pool = ProcessPoolExecutor(max_workers=workers)
    try:
        with (out / "flights.csv").open("w", newline="") as stream:
            for key, case in cases.items():
                for name in names:
                    rows = []
                    if pool:
                        jobs = [
                            (version, name, i, case)
                            for i in range(start, start + trials)
                        ]
                        iterator = pool.map(
                            eval_one, jobs, chunksize=max(1, trials // (3 * workers))
                        )
                    else:
                        p = pilot(version, name)
                        iterator = (
                            fly(version, name, i, case, agent=p)
                            for i in range(start, start + trials)
                        )
                    for data in iterator:
                        row = dict(scenario=key, **data)
                        if completed == 0:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        rows.append(row)
                        completed += 1
                        if progress:
                            progress(completed, total)
                    summary.append(summarize(rows, key))
                    stream.flush()
    finally:
        if pool:
            pool.shutdown()
    with (out / "summary.csv").open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(summary[0]))
        table.writeheader()
        table.writerows(summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary, out


def eval_one(args):
    return fly(*args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("version", choices=["v1", "v2"])
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--seed", type=int, default=10000)
    p.add_argument("--pilots", nargs="+", help="Specify one or more pilot IDs")
    p.add_argument("--scenarios", nargs="+", help="V2 preset IDs, default all")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--output", type=Path)
    opts = p.parse_args()
    names = opts.pilots or list(V1_NAMES if opts.version == "v1" else V2_NAMES)
    if opts.version == "v1":
        if opts.scenarios:
            p.error("Scenarios are reserved for V2.")
        cases = {"nominal": None}
    else:
        from v2.environment import PRESETS

        cases = {k: PRESETS[k] for k in opts.scenarios} if opts.scenarios else PRESETS

    def status(i, total):
        if i % max(10, total // 20) == 0 or i == total:
            print(f"{i}/{total}", flush=True)

    summary, out = run_suite(
        opts.version,
        names,
        cases,
        opts.seed,
        opts.trials,
        opts.output,
        status,
        opts.workers,
    )
    for r in summary:
        print(
            f"{r['scenario']:10} {r['controller']:11} pad {r['landings']}/{r['count']}   score {r['score']:7.1f}"
        )
    print(f"Results saved in {out}")
