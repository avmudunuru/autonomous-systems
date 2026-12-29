# Landing Lab

A two-stage LunarLander-v3 project for Apple Silicon. It runs locally. The two versions have separate controls, model folders and results. You can use either version at any time.

## Start with the replay

Open **LandingLab_Preview.html** in Safari or Chrome. This self-contained viewer replays recorded simulation states, including position, velocity, rotation and engine commands. No Python installation is needed. The starting seeds are fixed. You can change the pilot, scrub the time bar, record a comparison and download the original data. The example video is in **examples/LandingLab_Demo.mp4**.

## Run new flights on a Mac

1. Unzip the entire folder into a writable location. Keep all the files together.
2. Use an existing installation of [uv](https://docs.astral.sh/uv/getting-started/installation/) or Python 3.12. If you have neither, use the macOS universal installer for [Python 3.12.10](https://www.python.org/downloads/release/python-31210/) or install uv. The launcher can use uv to provision a separate Python 3.12 environment. It also accepts an existing Python 3.11 or 3.13.
3. Open Terminal. Type `cd ` with a trailing space, drag the unpacked **LandingLab** folder from Finder into Terminal, and press Return.
4. Run one launcher. The first launch needs an internet connection to install the Python packages in a private `.venv` folder. The project uses the CPU and includes trained example pilots.

```bash
bash V1.command
```

A local address opens in your default browser. Keep Terminal open. If the browser doesn't open, copy the address printed in Terminal. Use the tabs to switch versions. Press **Control+C** in Terminal to stop the server. Leave it running until any training job finishes.

The next time, you can go straight to fault testing with this command in the same folder.

```bash
bash V2.command
```

Both launchers open the same local interface on a free port. Each starts on its own tab. You only need one running window. Where Finder permits it, double-clicking the corresponding .command file also works. If you move the project after setup, recreate its project-local virtual environment in the new location. Your models live outside that folder.

## V1 · The reward experiment

This follows the supplied rocket-landing guide. Every pilot sees the same eight numbers and chooses among the same four actions in the original environment. The background artwork is a visualization of the simulation. No images go to the controller.

1. **Random actions.** Watch what happens without training.
2. **Standard PPO.** Run the same seed with the trained policy. PPO stands for proximal policy optimization. It adjusts the policy using feedback from past flights.
3. **Time penalty.** A small cost applies on every frame. Compare landing time and score on multiple starts.
4. **Hover bonus.** Look for a pilot that can keep earning points while delaying touchdown.
5. **Progress reward.** Turn on **Compare two pilots** and compare this pilot with Hover bonus. Does the higher training score correspond to the better landing?

Use **Run tests** for 10 or more matched starting seeds. **Score** is the original simulator reward. **Shaped** includes the additional training rule. **On pad** is a separate outcome. Test your own pilot on fresh seeds.

To train a small practice model choose **Train pilot → Quick check**. A 20,480-step run checks the setup and usually flies poorly. The 512,000-step setting matches the bundled V1 training budget. You can use all the included pilots without training.

## V2 · When you are ready

Switch tabs. Start with **Vertical speed freeze** and compare **Standard PPO** with **PPO + observer**. The observer estimates a stuck reading from changes in height. Both use the same neural network. In the sensor chart, the orange band marks the simulated failure. Follow the first pilot's true speed, sensor reading and controller input through the freeze.

Use the adjustment button beside the scenario selector to choose the fault and timing, gravity, wind, turbulence, fuel budget, thrust or sideways impulse. Set **Fuel** to zero for unlimited fuel. The starting seed controls the initial conditions. The **Retrained PPO** pilots use a second set of weights trained with changing conditions. **PID** uses a hand-coded feedback controller.

Start a short test on the current conditions before launching all 12 scenarios. The browser runs jobs one at a time. For large sweeps, the command-line evaluator supports multiple workers. Use a different range of seeds for final testing.

## Save your work

- **Record** captures the whole animation from the beginning at the selected playback speed. Keep the tab visible and avoid resizing it while recording. The file type is MP4 or WebM depending on browser support. On a Mac, Shift+Command+5 can capture the full interface.
- **Download flight telemetry** exports the displayed pilots' sensor readings, actions and true states. **Save CSV** exports the individual flights behind the displayed benchmark or latest test batch.
- **Train pilot** creates `runs/v1/` or `runs/v2/` with a new timestamp for each run. New pilots appear in the appropriate selector. The supplied weights remain unchanged. A quick check and a full training run are separate pilots.
- **Run tests** creates `reports/v1/` or `reports/v2/`. A report includes the configuration, a row per flight, and summaries in CSV and JSON. Reopening the app shows the bundled benchmark again. Your saved reports stay on disk.
- **models/** and **results/** contain the original example weights, settings, training histories and benchmarks. The complete training stack uses Python 3.12, Gymnasium, Box2D, PyTorch and Stable-Baselines3. No cloud credentials or GPU-specific setup are required.

## Optional terminal controls

Use these from the project folder after setup. You can choose just the commands you need.

```bash
.venv/bin/python train.py v1 baseline --steps 20480 --seed 42
.venv/bin/python evaluate.py v1 --trials 10 --seed 50000
.venv/bin/python train.py v2 robust --steps 614400 --seed 314
.venv/bin/python evaluate.py v2 --scenarios nominal speed wind --trials 100 --seed 60000 --workers 3
.venv/bin/python -m unittest discover -s tests -v
```

The evaluator defaults to bundled pilots. For a local model use `--pilots baseline run/FOLDER_NAME`, replacing `FOLDER_NAME` with a directory from the chosen version's runs folder. The browser includes selected local pilots automatically. The optional `--fresh` flag initializes V2 weights randomly. The default V2 starting point is a copy of the standard V1 weights.

## Where to make changes

| File | Role |
| --- | --- |
| `v1/rewards.py` | Four reward rules and the original Gymnasium environment |
| `v2/environment.py` | Scenario presets, faults, fuel, observer, and randomized training |
| `v2/pid.py` | Hand-coded PID controller |
| `common/flight.py` | Controller selection, flight metrics and telemetry |
| `common/policy.py` | NumPy inference and export of PPO weights |
| `train.py` and `evaluate.py` | Training and paired tests for each version |
| `lab.py` and `ui/` | Local service, dashboard and replay renderer |
| `make_preview.py` | Regenerate the offline viewer using bundled models |

The first tab can be used while you work on the V2 modules. See **EXPERIMENTS.md** for a first change you can implement and measure.

## Credits and scope

This starter kit, its example code, the saved training runs, simulation logs and the sample video were prepared with ChatGPT/Codex. The first experiment follows the supplied reward-shaping guide. Simulation physics come from [Gymnasium LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/) and Box2D. Training uses the [Stable-Baselines3 PPO implementation](https://stable-baselines3.readthedocs.io/en/stable/modules/ppo.html) and PyTorch. The kit uses original dashboard artwork.

This is a two-dimensional educational simulation. Physics, sensor models and cost units are simplified. Results describe these particular runs. Native Apple Silicon packages were checked by dependency resolution. The example flights, training, automated checks and browser tests ran on Linux. Small numerical differences between machines can change a trajectory.

For a maker portfolio, credit the starter code, guide and libraries. Separate the example results from your own work. Keep your hypotheses, decisions, changes, failed runs and fresh tests in the experiment journal.

