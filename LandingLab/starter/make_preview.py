"""Build a single-file, read-only replay from actual flight traces and CSV results."""

import json
from common.flight import ROOT, fly
from lab import state
from v2.environment import PRESETS


def archive(v, seed):
    data = state(v)
    data["names"] = {k: data["names"][k] for k in data["builtin"]}
    data["curves"] = {k: x for k, x in data["curves"].items() if k in data["builtin"]}
    cases = {"nominal": None} if v == "v1" else PRESETS
    traces = {
        s: {p: fly(v, p, seed, c, record=True) for p in data["names"]}
        for s, c in cases.items()
    }
    return dict(
        state=data,
        traces=traces,
        seed=seed,
        csv=(ROOT / "results" / v / "flights.csv").read_text(),
    )


if __name__ == "__main__":
    ui = ROOT / "ui"
    text = (ui / "index.html").read_text()
    text = text.replace(
        '<link rel="stylesheet" href="style.css">',
        "<style>" + (ui / "style.css").read_text() + "</style>",
    )
    stuff = {"v1": archive("v1", 10002), "v2": archive("v2", 30074)}
    embedded = json.dumps(stuff, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    text = text.replace(
        '<script id="embedded"></script>',
        "<script>window.LAB_ARCHIVE=" + embedded + ";</script>",
    )
    for name in ("scene", "app"):
        text = text.replace(
            f'<script src="{name}.js"></script>',
            "<script>" + (ui / f"{name}.js").read_text() + "</script>",
        )
    (ROOT / "LandingLab_Preview.html").write_text(text)
    print("Built LandingLab_Preview.html")
