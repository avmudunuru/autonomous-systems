# Weather-aware mapping in CARLA

[Portfolio](../README.md) · [Paper](paper.pdf) · [Python excerpts](src/excerpts.py) · [Data](data/)

**Can the car spend less energy building a map if it uses its cameras only when the weather is clear?** I kept the route fixed and changed which sensors contributed to the map.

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

The [recovered code](src/excerpts.py) includes two different paths. The offline LiDAR-only builder used a simpler yaw rotation and a translation. The fusion calculation used a 4 × 4 pose matrix. The [small alignment example](src/alignment_demo.py) checks three synthetic readings of the same point, including one after a 90° turn.

## How I ran the comparison

I used CARLA 0.9.16 on Windows 11 with an RTX 5070. A simulated Tesla Model 3 followed one route without other traffic or pedestrians. I advanced the simulation in synchronous 0.05-second steps and compared sunny, cloudy, rainy and changing weather. The paper calls the last condition *shuffling*. Its tables report averages over three runs.

- **LiDAR** supplied a 360° point cloud. I reshaped each scan with NumPy and filtered near-field returns, ground points and outliers.
- **Depth and semantic labels** supplied distance and object category from a forward view. I retained static classes such as roads, sidewalks, poles, buildings and vegetation. Figures 3 and 4 in the paper show the two camera feeds.
- **Continuous fusion** combined LiDAR, depth and semantic labels throughout the drive.
- **Switching** used the simulator’s weather variables. The January code chose LiDAR alone for precipitation at or above 5, cloudiness at or above 20, or fog density at or above 20. Otherwise it used all three sensors. RGB provided a display view only.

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

Compared with continuous fusion, switching saved **32.68%** in modeled cost, calculated as `100 × (1 − 1.019434 / 1.514236)`. It lost **11.207 percentage points** of coverage. LiDAR alone had the lowest modeled cost and slightly more coverage than switching. Switching had the highest reported overlap, by a small margin over LiDAR. The best choice depends on which property matters for the route.

### Reading the data

- [Energy](data/energy.csv) contains Tables 1–4. The two changing-weather fusion costs use the extra precision in the abstract. The other costs retain table precision. `system_on_s` is the single on-time field from Tables 1–3. Table 4 separates camera and LiDAR on-times, which can overlap. A blank field means the table did not report that breakdown.
- [Mapping](data/mapping.csv) contains Table 5. Coverage measures free or occupied one-metre cells within the trajectory bounds. Relative pose error (RPE) describes differences in relative motion. Density CV is the standard deviation of cell density divided by its mean. Jaccard overlap compares occupied voxels in early and late submaps.
- Modeled cost combines assumed sensor power times uptime with assumed CPU power times processing time, normalized by reference power and elapsed time. The comparison script starts with the published table values. Physical electricity use and battery range were outside this experiment.
- CARLA supplied ground-truth poses, weather state and semantic labels. The study measures mapping under known poses on one simulated route. A real vehicle would have to estimate those inputs.

## Code and data availability

Run from the repository root. The first command requires only Python. The last command uses NumPy.

```sh
python3 CARLA/analysis/compare.py
python3 -m pip install numpy
python3 CARLA/src/alignment_demo.py
```

[excerpts.py](src/excerpts.py) transcribes the weather classifier, BGRA depth decoder, yaw transform and roll/pitch/yaw rotation helper from January 2026 project messages. Imports and formatting have been normalized. The mode selector and 4 × 4 helper adapt recovered calculations into standalone functions. The demo and [comparison script](analysis/compare.py) were prepared for this repository.

The full acquisition loops, offline map builders and original sensor frames are outside this snapshot. The following paths identify the original outputs. They are documented here to distinguish the four pipelines.

| Pipeline | Recorded inputs | Map output |
| --- | --- | --- |
| LiDAR | `lidar_frames/*.npz` | `city_map.ply` |
| Depth and semantic labels | `depth_semantic_data/` with depth, labels and poses | `depth_semantic_map.ply` |
| Continuous fusion | `fusion_weather/frames/*.npz` | `fusion_map.ply` |
| Switching | `dynamic_switch_run/frames/*.npz` | `dynamic_switch_fused_map.ply` |

## Credits

Advith Varma Mudunuru and Pouyan Firouzabadi, *Energy and Accuracy Tradeoffs of Weather-Aware Sensor Selection for Autonomous Mapping*. I set up and tested the pipelines, compared the results and wrote the paper. Pouyan Firouzabadi mentored the research through Lumiere Education and is credited as coauthor. The public copy omits contact information, corrects a table heading typo and restores the end of the Figure 7 caption from an earlier version.

[CARLA](https://carla.org/) supplied the simulated city, sensors, vehicle and ground truth. I used [NumPy](https://numpy.org/) for array operations and [Open3D](https://www.open3d.org/) for point clouds. I used [ChatGPT](https://chatgpt.com/) to help draft and debug Python for route control, weather changes, sensor capture and scan alignment. The repository documentation, excerpt assembly and new checks also received AI assistance.
