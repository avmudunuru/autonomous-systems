# Landing Lab

[Portfolio](../README.md) · [Flight logs](data/) · [Analysis](analyze.py) · [Starter code](starter/) · [Offline replay](starter/LandingLab_Preview.html)

I wanted to know whether a high score meant a pilot had actually learned to land. Then I tested how the same kind of controller handled a frozen sensor or an underpowered engine.

**My work** was designing the comparisons, training pilots with the supplied code, running matched tests and analyzing the flight logs. The simulator, reward implementations, sensor observer, dashboard, example pilots and training code came from the [starter kit](starter/README.md). The starter’s example results are separate from my results below.

## V1 • When hovering paid better than landing

I compared four reward rules. For each one I tested three locally trained pilots on the same 100 starting seeds. A success means the lander came to rest with its center inside the pad.

| Reward rule | Run 101 | Run 202 | Run 303 | On pad | Timeouts | Mean original score | Mean shaped score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard PPO | 96 | 11 | 98 | 205/300 | 61 | 194.9 | 194.9 |
| Time penalty | 60 | 100 | 31 | 191/300 | 14 | 204.8 | 196.5 |
| Hover bonus | 0 | 0 | 0 | 0/300 | 300 | −34.1 | 918.7 |
| Progress reward | 82 | 48 | 95 | 225/300 | 23 | 195.4 | 186.0 |

The [hover rule](starter/v1/rewards.py) paid an extra point on every steady frame. All 300 flights reached the 20-second limit. The progress rule paid for the **change** in a stability measure and charged 0.02 per step. Holding still stopped generating a bonus.

The time-penalty pilot labeled 202 landed on all 100 starts. The one labeled 303 landed on 31. That spread is why I kept all three runs for every rule. The original score uses a common scale. Each shaped score uses that pilot’s own reward rule, so I judged performance by where the lander stopped.

## V2 • Faults and flight limits

I tested three retrained PPO pilots with the observer on 100 matched starts in each of 12 scenarios. Each cell under a run label counts landings out of 100.

![On-pad landings for 12 simulated scenarios](landings.svg)

| Scenario | 101 | 202 | 303 | Total | On pad |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | 99 | 91 | 99 | 289/300 | 96.3% |
| Vertical speed freeze | 99 | 91 | 99 | 289/300 | 96.3% |
| Altitude freeze | 99 | 91 | 99 | 289/300 | 96.3% |
| Altitude bias | 99 | 91 | 99 | 289/300 | 96.3% |
| 25% thrust loss | 96 | 93 | 98 | 287/300 | 95.7% |
| 50% thrust loss | 0 | 1 | 0 | 1/300 | 0.3% |
| Fuel limit 40 | 0 | 35 | 0 | 35/300 | 11.7% |
| Fuel limit 22 | 0 | 0 | 0 | 0/300 | 0.0% |
| Wind and turbulence | 48 | 48 | 45 | 141/300 | 47.0% |
| Low gravity | 82 | 56 | 79 | 217/300 | 72.3% |
| Lateral impulse | 68 | 68 | 86 | 222/300 | 74.0% |
| Combined faults | 80 | 83 | 87 | 250/300 | 83.3% |

The three sensor tests each matched the nominal landing count. When I cut main-engine thrust in half, 299 of 300 flights crashed. The two thrust settings leave an open question. Where between 25% and 50% loss does the landing rate start to fall?

### Isolating the observer

The three local V2 pilots all used the [observer](starter/v2/environment.py). To isolate its effect, I compared the **reference** `baseline` and `observer` controllers in the exports. Both load the same [network weights](starter/common/flight.py). When vertical speed gets stuck, the observer can estimate it from the change in scaled height between successive frames.

In 100 matched starts with a vertical speed freeze, both controllers landed on 93 starts. The observer brought five more onto the pad. Neither landed on the other two. That gives **93/100 without the observer and 98/100 with it**. These paired reference flights are excluded from my 4,800 local trials.

## How the pilot works

The [policy](starter/common/policy.py) reads eight values at 50 Hz. They describe position, velocity, tilt, angular velocity and two leg contacts. Two 64-unit hidden layers apply learned weights, biases and a tanh activation. PPO uses an actor to score actions and a critic to estimate future return while training. During replay the pilot chooses the highest-scoring action from coast, left jet, main engine and right jet.

V1 uses Gymnasium’s discrete LunarLander environment. V2 maps four actions onto the continuous engine interface so the simulator can scale thrust. The [scenario definitions](starter/v2/environment.py) control wind, fuel, gravity, disturbance and sensor faults. Fuel is measured in simulation cost units. The results describe this two-dimensional simulation.

## Audit my 4,800 trials

Run these commands from the top level of the repository. The first prints the results. The second also redraws the figure. Both use only the Python standard library.

```sh
python3 LandingLab/analyze.py
python3 LandingLab/analyze.py --chart LandingLab/landings.svg
```

| Source | Unique exports | Trials per local run | Local flights |
| --- | ---: | ---: | ---: |
| [V1 reward tests](data/v1/) | 12 | 100 | 1,200 |
| [V2 scenario tests](data/v2/) | 3 | 12 × 100 | 3,600 |
| **Total** | **15** | | **4,800** |

Each V2 export contains all 12 scenarios. I kept one copy per run after checking that the twelve differently named exports for that run were byte-for-byte identical. CSV filenames were shortened for GitHub. The file contents are unchanged.

Each file contains one local pilot whose `controller` begins with `run/` alongside five comparison pilots. The analysis identifies flights by version, controller ID, scenario and evaluation seed. It checks for inconsistent duplicates, retains the shared controls once and excludes those controls from the local totals. The filename labels 101, 202 and 303 distinguish the training runs. The CSV `seed` column records the 100 **evaluation** seeds 60000–60099.

My reported training total was approximately **7.99 million simulation steps**. The flight CSVs verify run IDs and evaluation outcomes. They do not contain training histories or local model weights. The [starter models](starter/models/) and [sample reports](starter/results/) belong to the kit.

## Try the starter simulator

For a quick replay, download the repository, extract it and open `LandingLab/starter/LandingLab_Preview.html` locally in a browser. It shows the starter’s recorded examples. For new flights on a Mac, see the [setup guide](starter/README.md). From the repository root, use one of these commands.

```sh
bash LandingLab/starter/V1.command
bash LandingLab/starter/V2.command
```

The first launch downloads packages into a local virtual environment. The [training program](starter/train.py) creates new runs. The [evaluator](starter/evaluate.py) tests pilots. The [flight code](starter/common/flight.py) defines outcomes, scores and timing.

## Credits

The project began with the guide *Training an AI to Land a Rocket with Reward Shaping — How It Works and How to Build It*. OpenAI’s ChatGPT and Codex prepared the supplied [starter kit](starter/), including its simulator interface, training and evaluation code, examples and replays. I used the kit to carry out my own tests. The repository analysis script, chart and documentation were prepared with AI assistance from my exported results.

The simulator uses [Gymnasium LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/), [Box2D](https://box2d.org/), [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/stable/modules/ppo.html), [PyTorch](https://pytorch.org/) and [NumPy](https://numpy.org/). The [requirements](starter/requirements.txt) pin the simulator dependencies.
