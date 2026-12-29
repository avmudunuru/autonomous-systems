"""Small NumPy inference path for SB3 PPO's default two-layer tanh MLP."""

import numpy as np

LAYERS = ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net")


def export(model, path):
    params = {k: v.detach().cpu().numpy() for k, v in model.policy.state_dict().items()}
    with open(path.with_suffix(".part"), "wb") as stream:
        np.savez_compressed(stream, **params)
    path.with_suffix(".part").replace(path)


def initialize(model, path):
    import torch

    with np.load(path, allow_pickle=False) as data:
        model.policy.load_state_dict({k: torch.from_numpy(v) for k, v in data.items()})


class Pilot:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.layers = [(data[k + ".weight"], data[k + ".bias"]) for k in LAYERS]

    def __call__(self, obs):
        (a, b), (c, d), (e, f) = self.layers
        h = np.tanh(a @ obs + b)
        return int(np.argmax(e @ np.tanh(c @ h + d) + f))
