# Autonomous systems

**Advith Mudunuru** · [CARLA mapping](CARLA/) · [Landing Lab](LandingLab/)

In CARLA, I turned two cameras off on purpose. In Landing Lab, I tested what happened when a sensor stopped updating halfway through a descent. Both projects started with a question about what a machine can still do with less information.

## Weather-aware mapping in CARLA

My first map was a clump of dots. I had been adding scans together as if the sensor had stayed in one place. Once I accounted for the car’s motion, the edges of buildings lined up and I could follow the street around the corner.

| Early scan stack | LiDAR map after alignment |
| :---: | :---: |
| ![An early point cloud with all scans piled together](CARLA/figures/early-map.webp) | ![Aligned LiDAR points outline the street and nearby buildings](CARLA/figures/lidar-map.png) |

I compared four ways of mapping the same simulated route. My switching rule kept LiDAR active and added depth and semantic labels in clear weather. When the weather changed during the drive, switching reduced **modeled energy cost by 32.68%** relative to continuous fusion. Map coverage fell from **58.182% to 46.975%**.

[Read the study](CARLA/paper.pdf) · [See the four maps](CARLA/README.md#four-maps-of-one-route) · [Inspect the recovered code](CARLA/src/excerpts.py) · [Check the calculations](CARLA/analysis/compare.py)

## Landing Lab

The pilot with the highest bonus-inclusive score never landed. I tested four reward rules on the same starting conditions. The hover bonus earned an average of **918.7 points** with **zero on-pad landings in 300 flights**. Rewarding improvement in stability and charging for elapsed time produced **225 on-pad landings in 300 flights**.

I also tested retrained pilots under 12 conditions. The biggest change came when I doubled the simulated loss of main-engine thrust.

![Three retrained pilots made 287 of 300 landings at 25% thrust loss and one at 50% loss. The chart includes all twelve scenarios.](LandingLab/landings.svg)

[See the experiments](LandingLab/) · [Inspect the flight logs](LandingLab/data/) · [Run the analysis](LandingLab/analyze.py) · [Open the starter simulator folder](LandingLab/starter/)

## Check both results

From the repository root, run the following commands with Python 3.10 or newer. Both use the standard library.

```sh
python3 CARLA/analysis/compare.py
python3 LandingLab/analyze.py
```

The [alignment example](CARLA/src/alignment_demo.py) also uses NumPy. The [offline flight viewer](LandingLab/starter/LandingLab_Preview.html) runs locally after downloading the repository. Its replays use example pilots. My own flight results are in the CSVs.

## Contributions and sources

I set up the CARLA experiments, tested the mapping pipelines, analyzed the results and wrote the paper with mentorship from coauthor Pouyan Firouzabadi. The CARLA folder includes recovered portions of the Python code, a small demonstration and the reported data. The complete capture scripts and raw scans are unavailable in this snapshot.

For Landing Lab, I used a supplied simulator, designed my own tests, trained pilots and analyzed their flights. I kept the starter code, sample weights and example results in a separate [starter folder](LandingLab/starter/). The local exports document **15 trained runs and 4,800 evaluation flights**.

I used OpenAI’s ChatGPT to help draft and debug CARLA code and to prepare the Landing Lab starter kit. ChatGPT and Codex helped organize this repository, transcribe excerpts, write the verification scripts and prepare the chart and documentation. Each project README explains what is included and how to interpret it.
