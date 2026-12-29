"""Local playback, training and testing service. No external services or accounts."""

import argparse
import csv
import json
import mimetypes
import re
import subprocess
import sys
import threading
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from common.flight import ROOT, catalog, fly, V1_NAMES, V2_NAMES
from evaluate import run_suite
from v1.rewards import MODES


def state(v):
    if v not in ("v1", "v2"):
        raise ValueError("Unknown version")
    if v == "v2":
        from v2.environment import PRESETS
    results = ROOT / "results" / v
    logs = {}
    for name in MODES if v == "v1" else ("robust",):
        with (ROOT / "models" / v / (name + ".csv")).open() as f:
            logs[name] = [
                [int(row["steps"]), float(row["training_reward_100"])]
                for row in csv.DictReader(f)
            ]
    names = catalog(v)
    for name in names:
        if name.startswith("run/"):
            path = ROOT / "runs" / v / name[4:] / "training.csv"
            if path.is_file():
                with path.open() as f:
                    logs[name] = [
                        [int(r["steps"]), float(r["training_reward_100"])]
                        for r in csv.DictReader(f)
                    ]
    return dict(
        names=names,
        builtin=list(V1_NAMES if v == "v1" else V2_NAMES),
        presets={k: asdict(c) for k, c in PRESETS.items()} if v == "v2" else {},
        curves=logs,
        summary=json.loads((results / "summary.json").read_text()),
    )


def checked_int(x, low, high):
    if type(x) != int or not low <= x <= high:
        raise ValueError(f"Enter a whole number from {low} to {high}.")
    return x


def case_for(v, b):
    if v == "v1":
        if b.get("case"):
            raise ValueError("V1 does not accept custom conditions.")
        return None
    from v2.environment import Scenario

    return Scenario(**b.get("case", {}))


def parse_pilots(v, b):
    pilots = b["pilots"]
    if (
        not isinstance(pilots, list)
        or not 1 <= len(pilots) <= 10
        or any(p not in catalog(v) for p in pilots)
    ):
        raise ValueError("Choose a valid pilot.")
    return list(dict.fromkeys(pilots))


def execute(b, progress):
    v = b["version"]
    seed = checked_int(b["seed"], 0, 2**31 - 1)
    if b["job"] == "train":
        mode = b["mode"]
        if mode not in (MODES if v == "v1" else ("robust",)):
            raise ValueError("Invalid training mode")
        steps = checked_int(b["steps"], 2048, 5000000)
        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "train.py"),
            v,
            mode,
            "--steps",
            str(steps),
            "--seed",
            str(seed),
        ]
        if b.get("fresh"):
            cmd.append("--fresh")
        proc = subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        recent = []
        for line in proc.stdout:
            print(line, end="", flush=True)
            recent.append(line.strip())
            match = re.match(r"(\d+)/(\d+)", line)
            if match:
                progress(*map(int, match.groups()))
        if proc.wait():
            raise ValueError(
                "Training stopped. Check Terminal. " + " ".join(recent[-2:])[:300]
            )
        return dict(message=recent[-1], names=catalog(v))
    if b["job"] != "test":
        raise ValueError("Unknown job")
    trials = checked_int(b["trials"], 1, 500)
    pilots = parse_pilots(v, b)
    if v == "v2":
        from v2.environment import PRESETS
    cases = (
        {"nominal": None}
        if v == "v1"
        else (PRESETS if b.get("all") else {"selected": case_for(v, b)})
    )
    summary, out = run_suite(v, pilots, cases, seed, trials, progress=progress)
    return dict(summary=summary, folder=out.relative_to(ROOT).as_posix())


class Job:
    def __init__(self):
        self.lock = threading.Lock()
        self.info = {"status": "idle"}

    def start(self, body):
        if not self.lock.acquire(blocking=False):
            raise ValueError("Finish the current experiment before starting another.")
        self.info = {
            "status": "working",
            "job": body["job"],
            "version": body["version"],
            "percent": 0,
        }

        def progress(n, total):
            self.info.update(
                percent=min(99, round(n * 100 / total)), count=n, total=total
            )

        def run():
            try:
                result = execute(body, progress)
                self.info.update(result=result, status="done", percent=100)
            except Exception as exc:
                self.info.update(status="error", message=str(exc))
            finally:
                self.lock.release()

        threading.Thread(target=run).start()


class Handler(BaseHTTPRequestHandler):
    def send_data(self, payload, kind="application/json", code=200):
        if isinstance(payload, dict):
            payload = json.dumps(
                payload, allow_nan=False, separators=(",", ":")
            ).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def good_host(self):
        return self.headers.get("Host") == self.server.host

    def do_GET(self):
        if not self.good_host():
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path == "/api/job":
            return self.send_data(dict(self.server.job.info))
        if path in ("/api/v1", "/api/v2"):
            return self.send_data(state(path[-2:]))
        if path in ("/", "/v1", "/v2", "/app.js", "/scene.js", "/style.css"):
            file = ROOT / "ui" / (path[1:] if "." in path else "index.html")
        elif re.fullmatch(
            r"/(results/(v1|v2|repeat)|reports/v[12]/[0-9-]+)/(summary.csv|flights.csv|experiment.json)",
            path,
        ):
            file = ROOT / path.lstrip("/")
        elif path == "/favicon.ico":
            return self.send_data(b"", "image/x-icon", 204)
        else:
            return self.send_error(404)
        if not file.is_file():
            return self.send_error(404)
        self.send_data(file.read_bytes(), mimetypes.guess_type(file)[0] or "text/plain")

    def do_POST(self):
        if (
            not self.good_host()
            or self.headers.get("Origin", "http://" + self.server.host)
            != "http://" + self.server.host
        ):
            return self.send_error(403)
        try:
            if self.headers.get_content_type() != "application/json":
                return self.send_error(415)
            size = checked_int(int(self.headers.get("Content-Length", 0)), 1, 16384)
            b = json.loads(self.rfile.read(size))
            v = b["version"]
            if v not in ("v1", "v2"):
                raise ValueError("Unknown version.")
            if self.path == "/api/flight":
                seed = checked_int(b["seed"], 0, 2**31 - 1)
                case = case_for(v, b)
                pilots = parse_pilots(v, b)
                if len(pilots) > 2:
                    raise ValueError("Choose up to two flights.")
                return self.send_data(
                    {"flights": [fly(v, k, seed, case, record=True) for k in pilots]}
                )
            if self.path == "/api/job":
                self.server.job.start(b)
                return self.send_data({"ok": True})
            self.send_error(404)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            self.send_data(dict(error=str(exc)), code=400)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", nargs="?", default="v1", choices=("v1", "v2"))
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.host = "127.0.0.1:" + str(server.server_port)
    server.job = Job()
    url = "http://" + server.host + "/" + args.version
    print(
        f"Landing Lab is ready at {url}\nKeep this window open. Press Control+C to stop.",
        flush=True,
    )
    if not args.no_browser:
        threading.Timer(0.4, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Closing Landing Lab.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
