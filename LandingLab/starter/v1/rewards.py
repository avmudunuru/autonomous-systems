"""Version 1 changes the training reward only. Physics and observations stay stock."""

import math
import gymnasium as gym

MODES = ("baseline", "time", "hover", "fixed")
TIME_COST = 0.02
BONUS = 1.0


def stable(s):
    return abs(float(s[4])) < 0.20 and math.hypot(s[2], s[3]) < 0.30


def potential(s):
    return 1.0 / (1.0 + abs(float(s[4])) + math.hypot(s[2], s[3]))


def bonus(mode, prev, state):
    if mode == "baseline":
        return 0.0
    if mode == "time":
        return -TIME_COST
    if mode == "hover":
        # Deliberately flawed. Staying still can pay again on every frame.
        return BONUS * float(stable(state))
    if mode == "fixed":
        # Improvement pays once. Waiting has a small cost.
        return BONUS * (potential(state) - potential(prev)) - TIME_COST
    raise ValueError(mode)


class RewardExperiment(gym.Wrapper):
    def __init__(self, env, mode):
        super().__init__(env)
        self.mode = mode

    def reset(self, **kwargs):
        self.prev, info = self.env.reset(**kwargs)
        return self.prev, info

    def step(self, action):
        obs, raw, end, timeout, info = self.env.step(action)
        reward = raw + bonus(self.mode, self.prev, obs)
        self.prev = obs
        return obs, reward, end, timeout, info


def create(mode="baseline"):
    env = gym.make("LunarLander-v3")
    return env if mode == "baseline" else RewardExperiment(env, mode)
