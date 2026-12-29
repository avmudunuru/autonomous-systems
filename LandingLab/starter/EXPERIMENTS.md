# Experiments and interpretation

## V1 · Can a higher score produce a worse landing?

All V1 flights use the stock discrete Gymnasium LunarLander-v3 physics, eight observations, four actions, 50 steps per second and the original 1,000-step limit. Each learned pilot uses Stable-Baselines3 PPO with two 64-unit hidden layers in its policy. The controller sees normalized position, velocity, tilt, spin and two leg-contact flags. It chooses coast, the left jet, the main engine or the right jet.

Only the reward changes. The time penalty is 0.02 per step. The flawed pilot gets an extra point on each frame with absolute tilt below 0.20 radians and scaled speed below 0.30. The corrected pilot gets the change in `1 / (1 + |tilt| + scaled speed)`, minus the same time penalty. When it holds still, the change is zero. The code is in `v1/rewards.py`.

The **original score** gives all pilots a common basis for comparison. The additional reward is disabled in the evaluation environment. The code separately calculates how much each pilot would have earned with its own bonus replayed. On-pad count comes from the physical outcome.

### Measured results

Each training run used 512,000 simulator steps per model. Both runs used identical evaluation seeds 10,000–10,049. Each column of counts refers to one trained policy evaluated on 50 starts.

| Pilot | Pad landings, training seed 42 | Pad landings, training seed 73 | Original score, seed 42 | Including shaping, seed 42 |
| --- | ---: | ---: | ---: | ---: |
| Random | 0/50 | — | −175.5 | −175.5 |
| Standard PPO | 48/50 | 21/50 | 262.4 | 262.4 |
| Time penalty | 47/50 | 46/50 | 258.4 | 252.2 |
| Hover bonus | 0/50 | 0/50 | −39.4 | 916.8 |
| Progress reward | 50/50 | 47/50 | 270.1 | 264.9 |

The hover policy timed out on 49 of 50 starts in the first run and all 50 in the repeat. The progress policy landed on the pad in 97 of 100 evaluations across the two training runs. The standard policy varied widely. Two training seeds are too few to establish general superiority.

The V1 viewer loads training seed 42. The second run's logs and weights live in `results/repeat` and `models/repeat`. Reproduce the second test with this command.

```bash
.venv/bin/python evaluate.py v1 --pilots repeat/baseline repeat/time repeat/hover repeat/fixed --seed 10000 --trials 50
```

## V2 · What happens with unreliable instruments?

The original neural network stays fixed in the first comparison. The observer identifies repeated speed readings that conflict with changing height. It estimates speed from successive heights. It can also integrate speed to estimate height when height freezes or jumps. It sees only the reported sensor values. The fault status and true state are for logging and visualization.

At 50 steps per second, the default sensor event starts at frame 70 and spans 35 observations, from 1.40 to 2.10 seconds. A thrust fault persists from frame 70 onward. A horizontal kick is a single impulse. Gravity, fuel budget and wind settings apply from reset. V2 maps the four actions to the continuous engine port so a main-engine command can deliver 50–100% power. Tests check that a nominal run matches V1.

The **PID** pilot combines position, integral and velocity feedback. **PPO + observer** adds sensor correction to the original V1 model. The retrained pilot starts from V1 standard weights and receives 614,400 additional steps with randomized cases, training seed 314 and the observer active. The **Retrained PPO alone** control disables that observer during evaluation.

### Pad landings out of 100 per cell

All five controllers face the same starting seeds within each scenario, 30,000–30,099. This gives 6,000 flights. The included CSV files retain failures, timeouts and off-pad landings.

| Scenario | PID | Standard PPO | PPO + observer | Retrained + observer | Retrained alone |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | 80 | 97 | 97 | 97 | 97 |
| Vertical speed freeze | 77 | 96 | 99 | 97 | 97 |
| Height freeze | 66 | 99 | 97 | 97 | 95 |
| Height bias | 94 | 97 | 97 | 97 | 94 |
| 25% thrust loss | 62 | 98 | 98 | 94 | 94 |
| 50% thrust loss | 0 | 0 | 0 | 0 | 0 |
| Fuel budget 40 | 77 | 42 | 42 | 4 | 4 |
| Fuel budget 22 | 6 | 0 | 0 | 0 | 0 |
| Wind and turbulence | 42 | 25 | 25 | 43 | 43 |
| Lower gravity | 100 | 78 | 78 | 83 | 83 |
| Sideways kick | 74 | 84 | 84 | 75 | 75 |
| Combined | 44 | 74 | 75 | 80 | 76 |

The extra training helped in wind and hurt in the fuel-limited cases. None of the pilots solved the 50% thrust-loss scenario in this test. The pilots get no explicit fuel gauge or engine-health input. The dashboard can display information the pilot never receives. The observer assumes a simplified discrete sensor failure and can mistake normal behavior for a bad reading. These results support further investigation of those assumptions.

The preview uses one illustrative V1 seed, 10002. The V2 example, 30074, was chosen because the two controllers had different outcomes under a speed freeze. The full tests show how often this happened across other starts. A short clip is only one example.

## Measurement definitions

- **On pad** means the simulator reported successful rest and the vehicle center finished within the pad's horizontal boundaries, two world units either side of center. This does not check that both feet are inside. Off-pad rests are counted separately.
- **Score** sums original rewards. A high score can occur on a flight that misses the pad. A timeout counts as a failed landing.
- **Contact speed** is the velocity magnitude one step before the first detected leg or hull contact. Its mean includes crashes and excludes flights without contact. **End offset** includes all outcomes.
- **Fuel used** is a cost proxy. A full main burn costs 0.30, a side burn 0.03, and coasting zero. A weaker burn costs proportionally less. Fuel never goes negative. The wrapper blocks commands when the remaining budget cannot pay for them.
- **Height** uses the simulator reference for a standing lander. Displayed meters and seconds are simulation units. The 2D physics and scale are illustrative.
- **Trace columns** record states after each step, preceded by the reset state. Action codes 0, 1, 2, 3 mean coast, left jet, main, right jet. The source column uses 0 for direct readings, 1 for height differences and 2 for integrated speed. The requested action can differ from the delivered one when fuel runs out.
- **Repeatability** depends on the training seed, simulator version, libraries and machine. The same evaluation seeds permit pairing within a scenario. The release checks all CSV aggregates against their raw rows.

## First independent experiment

**How long can the vertical speed reading freeze before landing performance changes?**

1. In V2 select the vertical speed freeze, compare Standard PPO with PPO + observer, and keep the start frame at 70. Write a prediction before testing.
2. Set the duration to 10 frames. Run a batch with 25 starts beginning at 50,000. Repeat for 25, 50 and 75 frames, keeping everything else fixed.
3. Compare outcomes by seed. Count how many times the observer rescues a flight and how many times it loses a landing that standard PPO made.
4. Inspect one failure of each kind. Change one rule, explain why, and test it on new starting seeds. Keep the original reports.

To make a new V2 preset permanent, add a line inside `PRESETS` in `v2/environment.py`, then restart the server. Here is one option.

```python
"long_freeze": Scenario(sensor="speed", start=70, duration=75),
```

The app lists the new preset automatically. The release benchmark stays fixed at 12 presets. Run a new batch to generate results for the new preset. Training uses `random_case`, which you can change separately. The V1 reward rules and saved model files are untouched.

## Journal template

- Date, goal and predicted outcome
- Version, pilot names, settings, training seed and evaluation seeds
- What I changed and why
- A failure worth reviewing, with the seed and timestamp
- Measurements before and after the change
- What the result supports, what remains uncertain, and the next experiment
- Code or assistance I used and the decisions I made myself

