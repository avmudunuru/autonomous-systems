"""Train one PPO pilot. Each invocation creates an independent run."""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def train(version, mode, steps, seed, fresh=False):
    from v1 import rewards
    from common.policy import export, initialize
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import BaseCallback

    torch.set_num_threads(1)
    if version == "v1":
        if mode not in rewards.MODES:
            raise ValueError("V1 options are baseline, time, hover and fixed.")
        factory = lambda: Monitor(rewards.create(mode))
    else:
        from v2.environment import training_env

        if mode != "robust":
            raise ValueError("Choose robust for V2.")
        factory = lambda: Monitor(training_env())
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run = ROOT / "runs" / version / (stamp + "-" + mode)
    run.mkdir(parents=True)
    print(f"Run {run.relative_to(ROOT)}", flush=True)
    vec = DummyVecEnv([factory for _ in range(8)])
    warm = version == "v2" and not fresh
    params = dict(
        n_steps=256,
        batch_size=128,
        n_epochs=5,
        learning_rate=0.00025 if warm else 0.0005,
        gamma=0.995,
        gae_lambda=0.97,
        ent_coef=0.006,
        seed=seed,
        device="cpu",
    )
    model = PPO("MlpPolicy", vec, **params)
    if warm:
        initialize(model, ROOT / "models" / "v1" / "baseline.npz")
    meta = dict(
        version=version,
        mode=mode,
        algorithm="PPO",
        parameters=params,
        requested_steps=steps,
        start_from="v1/baseline" if warm else "random",
    )
    (run / "settings.json").write_text(json.dumps(meta, indent=2))
    t = time.monotonic()

    class Progress(BaseCallback):
        def _on_step(self):
            return True

        def _on_rollout_end(self):
            n = self.num_timesteps
            if n % 20480 == 0 or n >= steps:
                episodes = list(self.model.ep_info_buffer)
                avg = sum(d["r"] for d in episodes) / max(1, len(episodes))
                length = sum(d["l"] for d in episodes) / max(1, len(episodes))
                with (run / "training.csv").open("a") as out:
                    if out.tell() == 0:
                        out.write("steps,training_reward_100,episode_length_100\n")
                    out.write(f"{n},{avg:.3f},{length:.1f}\n")
                print(
                    f"{n}/{steps} | last 100 reward {avg:.1f} | length {length:.0f} | {n / (time.monotonic() - t):.0f} steps/s",
                    flush=True,
                )
                if n % 102400 == 0:
                    export(self.model, run / f"checkpoint_{n}.npz")

    try:
        model.learn(total_timesteps=steps, callback=Progress())
        export(model, run / "policy.npz")
        meta["actual_steps"] = model.num_timesteps
        (run / "settings.json").write_text(json.dumps(meta, indent=2))
        print(f"Saved {run.relative_to(ROOT)}/policy.npz", flush=True)
    finally:
        vec.close()
    return run


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("version", choices=["v1", "v2"])
    p.add_argument("mode", choices=["baseline", "time", "hover", "fixed", "robust"])
    p.add_argument("--steps", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fresh", action="store_true", help="Start V2 with random weights.")
    args = p.parse_args()
    if args.steps is not None and args.steps < 1:
        p.error("Steps must be positive.")
    train(
        args.version,
        args.mode,
        args.steps or (204800 if args.version == "v1" else 614400),
        args.seed,
        args.fresh,
    )
