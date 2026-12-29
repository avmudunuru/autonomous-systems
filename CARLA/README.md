# Weather-aware mapping in CARLA

**Advith Mudunuru** · [Paper](paper.pdf) · [Mapping and energy code](#mapping-programs) · [Weather controls](#weather-and-world-controls) · [Results](#four-maps-of-one-route) · [Run the code](#run-the-code)

**Can a car spend less energy on mapping by using its cameras only in clear weather?** I tested four ways to build a map of a simulated city. The weather-aware strategy always used LiDAR and added depth and semantic labels when conditions were clear.

| Route through the city | Driver’s view in the simulator |
| :---: | :---: |
| ![Overhead view with the route marked in red](figures/route.png) | ![CARLA vehicle on the route, seen by the RGB display camera](figures/rgb.png) |

## Why the streetlight moved

A streetlight ten metres ahead of the car can be ten metres behind it a few seconds later. On my first attempt I plotted the two observations directly. That put the same light twenty metres apart on the map. Repeating the error across thousands of points collapsed the street into a [dense clump](figures/early-map.webp).

For the fusion calculations I used the sensor pose at capture time to convert each local point into world coordinates. Each column vector has a fourth component of 1 so the matrix can translate it as well as rotate it.

```math
\begin{bmatrix}p_{world}\\1\end{bmatrix}
=
\begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}
\begin{bmatrix}p_{sensor}\\1\end{bmatrix}
```

The [continuous fusion collector](src/continuous_fusion_capture.py) uses the LiDAR sensor’s full 4 × 4 transformation matrix for its live geometry measurements. The [offline LiDAR map builder](src/lidar_map.py) uses yaw and translation. A [small NumPy example](src/alignment_demo.py) shows why three observations, including one after a 90° turn, should all land on the same point.

## How I ran the comparison

I used CARLA 0.9.16 on Windows 11 with an RTX 5070. A simulated Tesla Model 3 followed one route without other traffic or pedestrians. I advanced the simulation in synchronous 0.05-second steps and compared sunny, cloudy, rainy and changing weather. The paper calls the last condition *shuffling*. Its tables report averages over three runs.

- **LiDAR** supplied a 360° point cloud. I reshaped each scan with NumPy and filtered near-field returns, ground points and outliers.
- **Depth and semantic labels** supplied distance and object category from a forward view. I retained static classes such as roads, sidewalks, poles, buildings and vegetation. Figures 3 and 4 in the paper show the two camera feeds.
- **Continuous fusion** combined LiDAR, depth and semantic labels throughout the drive.
- **Switching** used the simulator’s weather variables. The switching code chooses LiDAR alone for precipitation at or above 5, cloudiness at or above 20, or fog density at or above 20. Otherwise it uses all three sensors. RGB supplies the display view only.

## Four maps of one route

| Depth and semantic labels | LiDAR |
| :---: | :---: |
| ![Depth and semantic map with a central region missing](figures/depth-semantic-map.png) | ![LiDAR map with outlines around the buildings](figures/lidar-map.png) |
| **Continuous fusion** | **Weather-aware switching** |
| ![Map produced with all three sensors active](figures/continuous-map.png) | ![Map produced with the weather-based rule](figures/switching-map.png) |

The forward-facing cameras missed surfaces around a corner. The roof-mounted LiDAR could see to both sides of the vehicle. I compared the geometry in Open3D and used separate metrics to measure how much space each map covered and how consistently the observations overlapped.

| Strategy | Modeled cost in changing weather | Coverage | Translation RPE (m) | Rotation RPE (°) | Jaccard overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| LiDAR | 0.531 | 48.331% | 0.00296 | 0.05412 | 0.138 |
| Depth and semantic labels | 0.688 | 40.328% | 0.09015 | 0.43818 | 0.0733 |
| Continuous fusion | 1.514236 | 58.182% | 0.039187 | 0.19371 | 0.000 |
| Switching | 1.019434 | 46.975% | 0.04524 | 0.07907 | 0.142 |

The paper reports a **32.68% reduction in modeled energy cost** for switching compared with continuous fusion in changing weather. The calculation is `100 × (1 − 1.019434 / 1.514236)`. Both fusion loggers use the same 20 W reference. The LiDAR and depth/semantic loggers use 30 W, so the four scores need a common reference before ranking all four methods.

**How to read coverage.** The table preserves the paper’s figures. The versions archived here count cells differently. In [continuous fusion](src/continuous_fusion_capture.py), `MappingAccuracy.finalize` counts cells with at least five returns. In [switching](src/dynamic_switch_capture.py), `RunMetrics.compute_coverage_pct` counts all distinct free and occupied cells. Both use the area of a bounding rectangle as the denominator. To isolate the effect of switching, I would recompute both maps using one rule on the same grid, with matched route, speed and duration.

### Reading the data

- [Energy](data/energy.csv) contains Tables 1–4. The two changing-weather fusion costs use the extra precision in the abstract. The other costs retain table precision. `system_on_s` is the single on-time field from Tables 1–3. Table 4 separates camera and LiDAR on-times, which can overlap. A blank field means the table did not report that breakdown.
- [Mapping](data/mapping.csv) contains Table 5. The coverage column preserves the reported percentages. Relative pose error (RPE) describes differences in relative motion. Density CV is the standard deviation of cell density divided by its mean. Jaccard overlap compares occupied voxels in early and late submaps.
- Modeled cost combines assumed sensor power times uptime with assumed CPU power times processing time, normalized by reference power and elapsed time. The comparison script starts with the published table values. Physical electricity use and battery range were outside this experiment.
- CARLA supplied ground-truth poses, weather state and semantic labels. The study measures mapping under known poses on one simulated route. A real vehicle would have to estimate those inputs.

## Mapping programs

I ran two versions of each collector. One calculates mapping metrics. The other logs sensor uptime, saved file sizes and CPU time to estimate energy cost. Choose **one** collector per drive. The builder in the last column reads the saved frames from either version.

| Strategy | Mapping collector | Energy collector | Map builder |
| --- | --- | --- | --- |
| LiDAR | [Capture scans](src/lidar_capture.py) | [LiDAR energy](src/energy/lidar_slam_energy.py) | [Align scans](src/lidar_map.py) |
| Depth and semantics | [Capture images](src/depth_semantic_capture.py) | [Camera energy](src/energy/depth_semantic_energy.py) | [Project pixels](src/depth_semantic_map.py) |
| Continuous fusion | [Capture all streams](src/continuous_fusion_capture.py) | [Continuous energy](src/energy/continuous_fusion_energy.py) | [Fuse sensors](src/continuous_fusion_map.py) |
| Switching | [Select streams](src/dynamic_switch_capture.py) | [Switching energy](src/energy/dynamic_fusion_switching_energy.py) | [Fuse available streams](src/dynamic_switch_map.py) |

| Strategy | Recorded inputs | Map output |
| --- | --- | --- |
| LiDAR | `lidar_frames/frame_*.npz` | `city_map.ply` |
| Depth and semantics | `depth_semantic_data/` with paired arrays and `poses.txt` | `depth_semantic_map.ply` |
| Continuous fusion | `fusion_weather/frames/frame_*.npz` | `fusion_map.ply` |
| Switching | `dynamic_switch_run/frames/frame_*.npz` | `dynamic_switch_fused_map.ply` |

The switching collector creates the sensor actors and selects which frame queues to use. It changes the Traffic Manager speed setting and targets 4,000 frames. The other programs target 2,000. Starting at spawn point 0 alone does not guarantee identical trajectories. A controlled follow-up would replay the same route, speed and weather sequence.

## Weather and world controls

The collectors read `world.get_weather()`. The following scripts control the same CARLA server.

| Script | Behavior |
| --- | --- |
| [Sunny](src/weather/set_sunny_weather.py) | Clears clouds, precipitation and fog. |
| [Cloudy](src/weather/set_cloudy_weather.py) | Sets cloudiness and fog density to 30. |
| [Rainy](src/weather/set_rainy_weather.py) | Sets precipitation to 80 and wetness to 90. |
| [Random cycling](src/weather/weather_daemon_random.py) | Chooses a different preset every 5–10 seconds of wall time. It exits when it detects an external weather change. |
| [Clear world](src/weather/clear_world.py) | Disables synchronous mode and removes vehicles, sensors, walkers and walker controllers. Use only between runs in a dedicated session. |

## Reading the energy logs

Each energy collector writes `run_metrics.json` in its capture folder. The four programs preserve the measurements and settings in the archived code. D1 is a dimensionless estimate.

```math
D_1 = \frac{\sum_i P_i t_i + P_{\mathrm{CPU}} t_{\mathrm{CPU}}}{P_{\mathrm{ref}} t_{\mathrm{wall}}}
```

The times are in seconds. The CPU proxy uses 15 W. Sensor uptime tracks logical activity in the program, including RGB when the display camera is active.

- **Power assumptions.** LiDAR and depth/semantic programs use a 30 W reference. The latter assigns semantic processing 3 W. The two fusion loggers use 20 W and include semantic processing in CPU time without a separate sensor charge. A four-way comparison needs consistent power assumptions.
- **File rate.** Each original logger increments `bytes_written["total"]` twice when `add_file_bytes` uses its default label. That doubles the file rate in `bandwidth_Bps`, expressed in bytes per second. The paper’s column is labeled bits per second. The [verification tool](analysis/compare.py) can count the saved files once and print both units for a new run. The byte count does not enter D1.
- **Evidence.** The supplied tables retain the paper’s figures. The original sensor frames, exact weather sequence and per-run JSON logs are unavailable here. Checking the arithmetic in the paper and independently repeating the original drives are different tests.

## Run the code

### Without a simulator

Start in the folder containing this README. The comparison uses the Python standard library. The second check uses NumPy and synthetic observations.

```sh
python -B analysis/compare.py
python -m pip install numpy
python -B src/alignment_demo.py
```

The [alignment example](src/alignment_demo.py) and its [helpers](src/excerpts.py) check that three observations of a streetlight converge on `[10, 2, 3]`. They also check the weather thresholds and depth decoding. The experiment programs run independently of these review tools.

### With a simulator

**Use a dedicated CARLA session and a fresh working directory for every drive.** Both collector versions remove simulation actors and delete their existing capture folder at startup. They share output paths. Back up old recordings and logs before starting a collector.

Start CARLA 0.9.16 with the desired town loaded on `localhost:2000`. Use a compatible Python environment with the matching CARLA Python API, Traffic Manager port 8000 and a graphical display. From this CARLA project folder install the [other dependencies](requirements.txt).

```sh
python -m pip install -r requirements.txt
python -c "import carla, numpy, pygame, open3d"
```

**Example 1. Map a sunny drive.** Set the weather, record a drive and run the matching map builder in the same working directory.

```sh
python src/weather/set_sunny_weather.py
mkdir run-fusion-01
cd run-fusion-01
python ../src/continuous_fusion_capture.py
python ../src/continuous_fusion_map.py
```

The builder writes `fusion_map.ply`. If you use the LiDAR-only builder, close its Open3D viewer to let it save the file.

**Example 2. Measure switching in changing weather.** Begin with both terminals in this CARLA project folder. Run the controller in the first terminal and leave it running during the drive.

```sh
python src/weather/weather_daemon_random.py
```

In the second terminal, run the energy collector. Stop the weather controller with Ctrl+C when the drive ends.

```sh
mkdir run-switch-01
cd run-switch-01
python ../src/energy/dynamic_fusion_switching_energy.py
python ../analysis/compare.py --run dynamic_switch_run/run_metrics.json
```

The last command recalculates D1 using the settings in that log. With the complete capture folder present it also measures the rate from the files on disk. It reads local files without changing them.

## Credits

Advithvarma Mudunuru and Pouyan Firouzabadi, *Energy and Accuracy Tradeoffs of Weather-Aware Sensor Selection for Autonomous Mapping*. I set up and tested the pipelines, compared the results and wrote the paper. Pouyan Firouzabadi mentored the research through Lumiere Education and is credited as coauthor. The public copy omits contact information, corrects a table heading typo and restores the end of the Figure 7 caption from an earlier version.

[CARLA](https://carla.org/) supplied the simulated city, sensors, vehicle and ground truth. I used [NumPy](https://numpy.org/) for array operations, [Pygame](https://www.pygame.org/) for display and [Open3D](https://www.open3d.org/) for point clouds. I used [ChatGPT](https://chatgpt.com/) to help draft and debug Python for route control, weather changes, sensor capture and scan alignment. ChatGPT and Codex also helped organize and check the source, prepare the standalone examples and verification tools, and document the repository.
