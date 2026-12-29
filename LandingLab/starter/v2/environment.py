"""Version 2 laboratory. All changes live outside the original V1 environment."""

from dataclasses import dataclass
import math
import gymnasium as gym
import numpy as np

# Gymnasium scales vertical displacement by 1/H and vertical speed by H/FPS.
# One simulation step changes scaled height by scaled speed / H**2.
H = 400 / 30 / 2
FPS = 50


@dataclass(frozen=True)
class Scenario:
    gravity: float = -10.0
    wind: float = 0.0
    turbulence: float = 0.0
    fuel: float = 0.0  # zero means unlimited, otherwise score-cost units
    thrust: float = 1.0  # delivered fraction of a main-engine command
    kick: float = 0.0  # instantaneous horizontal velocity change (world units/s)
    sensor: str = "none"
    bias: float = 0.15  # scaled altitude offset during a bias event
    start: int = 70  # first affected controller observation, zero based
    duration: int = 35  # sensor failure duration in frames

    def __post_init__(self):
        bounds = {
            "gravity": (-11.99, -0.1),
            "wind": (0, 20),
            "turbulence": (0, 2),
            "fuel": (0, 250),
            "thrust": (0.5, 1.0),
            "kick": (-5, 5),
            "bias": (-0.5, 0.5),
            "start": (1, 999),
            "duration": (1, 1000),
        }
        for key, (lo, hi) in bounds.items():
            x = getattr(self, key)
            if type(x) not in (int, float) or not math.isfinite(x) or not lo <= x <= hi:
                raise ValueError(f"{key} must be between {lo} and {hi}")
        if type(self.start) != int or type(self.duration) != int:
            raise ValueError("Start and duration use whole frames.")
        if self.sensor not in ("none", "height", "speed", "bias"):
            raise ValueError("Unknown sensor event")


# Add an experiment by adding a scenario here. The dashboard and CLI discover it.
PRESETS = {
    "nominal": Scenario(),
    "speed": Scenario(sensor="speed"),
    "height": Scenario(sensor="height"),
    "bias": Scenario(sensor="bias"),
    "reduced": Scenario(thrust=0.75),
    "engine": Scenario(thrust=0.5),
    "budget": Scenario(fuel=40),
    "fuel": Scenario(fuel=22),
    "wind": Scenario(wind=14, turbulence=1.3),
    "gravity": Scenario(gravity=-5.5),
    "kick": Scenario(kick=2.4),
    "combined": Scenario(sensor="speed", thrust=0.75, kick=1.1, wind=6, turbulence=0.4),
}


def random_case(rng):
    # Include nominal flights so a robust policy can still practice ordinary landings.
    if rng.random() < 0.22:
        return Scenario()
    return Scenario(
        gravity=float(rng.uniform(-11, -6.0)) if rng.random() < 0.45 else -10.0,
        wind=float(rng.uniform(0, 14)) if rng.random() < 0.4 else 0.0,
        turbulence=float(rng.uniform(0, 1.3)) if rng.random() < 0.4 else 0.0,
        fuel=float(rng.uniform(24, 60)) if rng.random() < 0.30 else 0.0,
        thrust=float(rng.uniform(0.50, 1.0)) if rng.random() < 0.45 else 1.0,
        kick=float(rng.uniform(-2.6, 2.6)) if rng.random() < 0.35 else 0.0,
        sensor=str(rng.choice(["speed", "height", "bias", "none", "none"])),
        bias=float(rng.uniform(-0.25, 0.25)),
        start=int(rng.integers(32, 112)),
        duration=int(rng.integers(10, 70)),
    )


class Observer:
    """Cross-check readings using just the values a pilot could see."""

    def __init__(self):
        self.last = None
        self.last_raw = None
        self.source = "direct"

    def read(self, sensor):
        s = sensor.copy()
        self.source = "direct"
        if self.last is not None:
            measured_v = (float(sensor[1]) - float(self.last_raw[1])) * H**2
            predicted_y = float(self.last[1]) + float(sensor[3]) / H**2
            # A constant velocity reading paired with changing displacement.
            if (
                sensor[3] == self.last_raw[3]
                and abs(measured_v - sensor[3]) > 0.0004
                and abs(measured_v) < 3
            ):
                s[3] = measured_v
                self.source = "height difference"
            elif abs(sensor[1] - predicted_y) > 0.015 or (
                sensor[1] == self.last_raw[1] and abs(sensor[3]) > 0.0005
            ):
                s[1] = predicted_y
                self.source = "speed integration"
        self.last_raw = sensor.copy()
        self.last = s
        return s


class Lab(gym.Wrapper):
    """Map the same four controls to Gymnasium's continuous engine port."""

    def __init__(self, case=None, *, randomize=False, recover=False):
        super().__init__(gym.make("LunarLander-v3", continuous=True))
        self.action_space = gym.spaces.Discrete(4)
        self.case = case or Scenario()
        self.randomize = randomize
        self.recover = recover
        self.rng = None

    def reset(self, *, seed=None, options=None):
        if self.rng is None or seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.randomize:
            self.case = random_case(self.rng)
        c = self.case
        ship = self.unwrapped
        ship.gravity = c.gravity
        ship.enable_wind = c.wind > 0 or c.turbulence > 0
        ship.wind_power = c.wind
        ship.turbulence_power = c.turbulence
        self.t = 0
        self.used = 0.0
        self.frozen = None
        self.observer = Observer()
        self.action_sent = 0
        self.true, info = self.env.reset(seed=seed, options=options)
        return self.observe(), info

    def observe(self):
        c = self.case
        self.sensor = self.true.copy()
        self.fault = c.sensor != "none" and c.start <= self.t < c.start + c.duration
        if self.t == c.start - 1:
            self.frozen = self.sensor.copy()
        if self.fault:
            if c.sensor == "speed":
                self.sensor[3] = self.frozen[3]
            elif c.sensor == "height":
                self.sensor[1] = self.frozen[1]
            elif c.sensor == "bias":
                self.sensor[1] += c.bias
        return self.observer.read(self.sensor) if self.recover else self.sensor.copy()

    def step(self, action):
        c = self.case
        if self.t == c.start and c.kick:
            body = self.unwrapped.lander
            body.ApplyLinearImpulse((body.mass * c.kick, 0.0), body.worldCenter, True)
        power = c.thrust if self.t >= c.start else 1.0
        cost = (0.0, 0.03, 0.30 * power, 0.03)[action]
        if c.fuel and self.used + cost > c.fuel + 1e-8:
            action, cost = 0, 0.0
        self.used += cost
        self.action_sent = int(action)
        # A positive main command produces 50..100% power. Tiny epsilon gives half.
        main = max(1e-7, 2 * power - 1) if action == 2 else 0.0
        side = (0.0, -1.0, 0.0, 1.0)[action]
        self.true, raw, done, timeout, info = self.env.step(
            np.array([main, side], np.float32)
        )
        self.t += 1
        return self.observe(), raw, done, timeout, info


def training_env():
    return Lab(randomize=True, recover=True)
