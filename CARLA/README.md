# Weather-aware mapping in CARLA

**Advith Mudunuru** · [Paper](paper.pdf) · [Mapping programs](#mapping-programs) · [Results](#four-maps-of-one-route) · [Run the code](#run-the-code)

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

In changing weather, switching reduced the study’s **modeled energy cost by 32.68%** relative to continuous fusion. The calculation is `100 × (1 − 1.019434 / 1.514236)`. LiDAR alone had the lowest reported cost.

**How to read coverage.** The table preserves the paper’s figures. The versions archived here count cells differently. In [continuous fusion](src/continuous_fusion_capture.py), `MappingAccuracy.finalize` counts cells with at least five returns. In [switching](src/dynamic_switch_capture.py), `RunMetrics.compute_coverage_pct` counts all distinct free and occupied cells. Both use the area of a bounding rectangle as the denominator. To isolate the effect of switching, I would recompute both maps using one rule on the same grid, with matched route, speed and duration.

### Reading the data

- [Energy](data/energy.csv) contains Tables 1–4. The two changing-weather fusion costs use the extra precision in the abstract. The other costs retain table precision. `system_on_s` is the single on-time field from Tables 1–3. Table 4 separates camera and LiDAR on-times, which can overlap. A blank field means the table did not report that breakdown.
- [Mapping](data/mapping.csv) contains Table 5. The coverage column preserves the reported percentages. Relative pose error (RPE) describes differences in relative motion. Density CV is the standard deviation of cell density divided by its mean. Jaccard overlap compares occupied voxels in early and late submaps.
- Modeled cost combines assumed sensor power times uptime with assumed CPU power times processing time, normalized by reference power and elapsed time. The comparison script starts with the published table values. Physical electricity use and battery range were outside this experiment.
- CARLA supplied ground-truth poses, weather state and semantic labels. The study measures mapping under known poses on one simulated route. A real vehicle would have to estimate those inputs.

## Mapping programs

Each row links a capture program to the map builder that reads its files. The eight programs in this table come from the original project code, separated into individual files with descriptive names. Their calculations are unchanged.

| Strategy | Capture | Build the map | Capture folder | Output |
| --- | --- | --- | --- | --- |
| LiDAR | [Record scans](src/lidar_capture.py) | [Align scans](src/lidar_map.py) | `lidar_frames/` | `city_map.ply` |
| Depth and semantics | [Record images](src/depth_semantic_capture.py) | [Project pixels](src/depth_semantic_map.py) | `depth_semantic_data/` | `depth_semantic_map.ply` |
| Continuous fusion | [Record all three streams](src/continuous_fusion_capture.py) | [Combine the streams](src/continuous_fusion_map.py) | `fusion_weather/` | `fusion_map.ply` |
| Weather-aware switching | [Select streams](src/dynamic_switch_capture.py) | [Combine available streams](src/dynamic_switch_map.py) | `dynamic_switch_run/` | `dynamic_switch_fused_map.ply` |

The LiDAR collector writes one `.npz` per scan. The depth and semantic collector pairs `.npy` images with `poses.txt`. Both fusion collectors write `.npz` files in a `frames/` subfolder. The switching mapper uses the camera arrays only when they are present.

### Scope of the archive

- The capture programs read weather through `world.get_weather()`. Set or vary the weather separately. The original weather controller, per-frame recordings and timing logs are not included.
- The switching collector creates all the sensor actors, then selects which frame queues to use. It also changes the Traffic Manager speed setting. The switching program sets a frame target of 4,000 and the other three use 2,000. All start at spawn point 0 in the loaded town and use Traffic Manager. These settings alone do not guarantee identical trajectories.
- The capture programs here calculate mapping metrics. The separate code used to log energy costs is not included. [compare.py](analysis/compare.py) checks the arithmetic using reported aggregates. Reproducing the modeled costs from scratch would require the original timing measurements and power assumptions.

## Run the code

### Check the reported numbers and the alignment example

Run these commands from the folder containing this README. The cost comparison uses the Python standard library. The second check uses NumPy and synthetic inputs, so both checks work without a simulator.

```sh
python -B analysis/compare.py
python -m pip install numpy
python -B src/alignment_demo.py
```

The example checks a streetlight at world coordinates `[10, 2, 3]`, the weather thresholds and the camera depth decoder. [excerpts.py](src/excerpts.py) contains the standalone helpers and adaptations used by this example. Those two files support the demonstration. The eight programs above run independently of them.

### Capture a new drive and build a point cloud

**Use a dedicated CARLA session and a fresh working directory for every run.** Each capture script removes vehicles, walkers and sensors from the simulation and deletes its existing capture folder in the current directory. Back up previous recordings before running a collector. The map builders also reuse their output filenames.

1. Start CARLA 0.9.16 with the desired town loaded on `localhost:2000`. Use a compatible Python environment with CARLA’s matching Python API. The scripts use Traffic Manager on port 8000 and a graphical display.
2. From the folder containing this README, install the [Python dependencies](requirements.txt) in that environment. If your system uses `python3`, substitute that command for `python` throughout.
3. Run **one** pair from the table in a new directory. The example uses continuous fusion. Run the map builder only after the collector has finished and written frames.

```sh
python -m pip install -r requirements.txt
python -c "import carla, numpy, pygame, open3d"
mkdir run-fusion-01
cd run-fusion-01
python ../src/continuous_fusion_capture.py
python ../src/continuous_fusion_map.py
```

The map builder reads `fusion_weather/frames/` and writes `fusion_map.ply`. Keep each pair in the same working directory. For another pair, start back in the CARLA folder, choose a fresh directory name and substitute both filenames from the table. The LiDAR-only builder saves `city_map.ply` after you close its Open3D viewer.

## Credits

Advithvarma Mudunuru and Pouyan Firouzabadi, *Energy and Accuracy Tradeoffs of Weather-Aware Sensor Selection for Autonomous Mapping*. I set up and tested the pipelines, compared the results and wrote the paper. Pouyan Firouzabadi mentored the research through Lumiere Education and is credited as coauthor. The public copy omits contact information, corrects a table heading typo and restores the end of the Figure 7 caption from an earlier version.

[CARLA](https://carla.org/) supplied the simulated city, sensors, vehicle and ground truth. I used [NumPy](https://numpy.org/) for array operations, [Pygame](https://www.pygame.org/) for display and [Open3D](https://www.open3d.org/) for point clouds. I used [ChatGPT](https://chatgpt.com/) to help draft and debug Python for route control, weather changes, sensor capture and scan alignment. ChatGPT and Codex also helped separate and check the archived scripts, prepare the standalone examples and document the repository.
