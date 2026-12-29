"""Same evaluation code powers the app, CSV files and videos."""

import math
from pathlib import Path
import numpy as np
from common.policy import Pilot
from v1 import rewards

ROOT = Path(__file__).resolve().parents[1]
FPS = 50
WIDTH, HEIGHT = 20.0, 400 / 30
V1_NAMES = {
    "random": "Random actions",
    "baseline": "Standard PPO",
    "time": "Time penalty",
    "hover": "Hover bonus",
    "fixed": "Progress reward",
}
V2_NAMES = {
    "pid": "PID",
    "baseline": "Standard PPO",
    "observer": "PPO + observer",
    "robust": "Retrained PPO + observer",
    "raw": "Retrained PPO alone",
}
# Telemetry is sampled after each physics step. The first row is the reset state.
FIELDS = [
    "x",
    "y",
    "vx",
    "vy",
    "tilt",
    "left",
    "right",
    "action",
    "score",
    "shaped",
    "used",
    "fault",
    "sensor_y",
    "sensor_vy",
    "input_y",
    "input_vy",
    "source",
    "requested",
]


def catalog(version):
    if version not in ("v1", "v2"):
        raise ValueError("Unknown version")
    names = dict(V1_NAMES if version == "v1" else V2_NAMES)
    for p in sorted((ROOT / "runs" / version).glob("*/policy.npz"), reverse=True):
        run = p.parent.name
        names["run/" + run] = (
            f"Local {run.rsplit('-', 1)[-1]} · {run[:8]} {run[9:11]}:{run[11:13]}:{run[13:15]}"
        )
    return names


def weights(version, name):
    if version == "v1" and name.startswith("repeat/") and name[7:] in rewards.MODES:
        return ROOT / "models" / "repeat" / (name[7:] + ".npz")
    if name not in catalog(version):
        raise ValueError("Unknown controller")
    if name.startswith("run/"):
        return ROOT / "runs" / version / name[4:] / "policy.npz"
    if name in ("baseline", "observer"):
        return ROOT / "models" / "v1" / "baseline.npz"
    if name in ("robust", "raw"):
        return ROOT / "models" / "v2" / "robust.npz"
    return ROOT / "models" / version / (name + ".npz")


def pilot(version, name):
    if name == "random" and version == "v1":
        return None
    if name == "pid" and version == "v2":
        from v2.pid import PID

        return PID()
    return Pilot(weights(version, name))


def sample(truth, sensor, obs, action, wanted, score, shaped, fuel, fault, source):
    x, y, vx, vy, angle, _, left, right = map(float, truth)
    half = HEIGHT / 2
    raw = (
        x * 10,
        y * half,
        vx * 5,
        vy * FPS / half,
        math.degrees(angle),
        left,
        right,
        action,
        score,
        shaped,
        fuel,
        int(fault),
        sensor[1] * half,
        sensor[3] * FPS / half,
        obs[1] * half,
        obs[3] * FPS / half,
        source,
        wanted,
    )
    return [
        round(float(n), 5) if isinstance(n, (float, np.floating)) else n for n in raw
    ]


def fly(version, name, seed, case=None, record=False, agent=None):
    if type(seed) != int or not 0 <= seed < 2**31:
        raise ValueError("Use a seed between 0 and 2147483647")
    if agent is None or name == "pid":
        agent = pilot(version, name)
    if version == "v1":
        if case is not None:
            raise ValueError("V1 is always the stock environment.")
        env = rewards.create()  # no extra rewards applied to the scored environment
    elif version == "v2":
        from v2.environment import Lab

        env = Lab(
            case, recover=name in ("observer", "robust") or name.startswith("run/")
        )
    else:
        raise ValueError("Unknown version")
    mode = (
        name.split("-")[-1].split("/")[-1]
        if version == "v1" and name != "random"
        else "baseline"
    )
    rows = []
    try:
        obs, _ = env.reset(seed=seed)
        env.action_space.seed(seed)
        truth = obs
        score = shaped = fuel = 0.0
        sensor_frames = interventions = 0
        first_speed = None
        if record:
            u = env.unwrapped
            origin = u.helipad_y + 18 / 30
            points = [poly[0] for poly in u.sky_polys] + [u.sky_polys[-1][1]]
            ground = [[round(x - 10, 4), round(y - origin, 4)] for x, y in points]
            rows.append(sample(truth, truth, obs, 0, 0, 0, 0, 0, False, 0))
        for n in range(1, 1001):
            wanted = env.action_space.sample() if agent is None else agent(obs)
            prev = truth
            obs, raw, done, timeout, _ = env.step(wanted)
            score += raw
            if version == "v1":
                truth = sensor = obs
                action = int(wanted)
                fuel += (0.0, 0.03, 0.30, 0.03)[action]
                shaped += raw + rewards.bonus(mode, prev, truth)
                fault, source = False, 0
            else:
                truth, sensor = env.true, env.sensor
                action, fuel = env.action_sent, env.used
                fault = env.fault
                source = {"direct": 0, "height difference": 1, "speed integration": 2}[
                    env.observer.source
                ]
                sensor_frames += int(fault)
                interventions += int(source != 0)
                shaped = score
            if first_speed is None and (
                truth[6] or truth[7] or env.unwrapped.game_over
            ):
                first_speed = math.hypot(
                    float(prev[2]) * 5, float(prev[3]) * FPS / (HEIGHT / 2)
                )
            if record:
                rows.append(
                    sample(
                        truth,
                        sensor,
                        obs,
                        action,
                        int(wanted),
                        score,
                        shaped,
                        fuel,
                        fault,
                        source,
                    )
                )
            if done or timeout:
                break
        x = float(truth[0]) * 10
        rested = bool(done and raw == 100)
        on_pad = rested and abs(x) <= 2
        outcome = (
            "On pad"
            if on_pad
            else "Off pad"
            if rested
            else "Time limit"
            if not done
            else "Out of bounds"
            if abs(x) >= 10
            else "Crash"
        )
        result = dict(
            seed=seed,
            controller=name,
            outcome=outcome,
            on_pad=int(on_pad),
            rested=int(rested),
            score=round(float(score), 4),
            training_score=round(float(shaped), 4),
            seconds=n / FPS,
            fuel=round(fuel, 4),
            offset=round(abs(x), 4),
            contact_speed=None if first_speed is None else round(first_speed, 4),
            fault_frames=sensor_frames,
            observer_frames=interventions,
        )
        if record:
            return dict(
                result=result, frames=rows, ground=ground, fps=FPS, fields=FIELDS
            )
        return result
    finally:
        env.close()
