# =========================
# Fusion dynamic switch code (mapping accuracy metrics only; prints 5 metrics at end; otherwise unchanged)
# =========================
#!/usr/bin/env python3
import os
import shutil
import queue
import time
import json
import threading
from collections import defaultdict

import numpy as np
import pygame
import carla

###################################
# METRICS LOGGER (mapping accuracy only)
###################################
class RunMetrics:
    """
    Computes mapping-accuracy metrics at the end (prints even on early stop):
      1) RPE_trans_m (↓)
      2) RPE_rot_deg (↓)
      3) Coverage_% (↑)  [free-space explored via ray tracing on 1m grid]
      4) Density_CV (↓)
      5) Jaccard_overlap (↑)

    IMPORTANT: Does NOT change collection/saving behavior. Only records info and prints at end.
    """

    def __init__(self, save_dir):
        self.save_dir = save_dir

        # frame_id -> pose (x,y,z, roll,pitch,yaw)
        self.poses = {}
        self.frames_saved = 0

        # bounded world-geometry samples per frame (used for Jaccard)
        self.max_points_per_frame = 6000
        self.geom_world_samples = {}

        # Free-space explored coverage bookkeeping (1m grid)
        self.grid_res_m = 1.0
        self.free_cells = set()
        self.occupied_cells = set()

        # Occupied-cell point counts (for Density_CV)
        self.occ_cell_counts = defaultdict(int)

        # Locks/timing placeholders (not printed)
        self._frame_t0 = None
        self._lock = threading.Lock()

    def tick(self, active_dict):
        # kept to avoid changing call-sites; no-op for mapping metrics
        return

    def frame_start(self):
        self._frame_t0 = time.perf_counter()

    def frame_end(self):
        self._frame_t0 = None

    def add_file_bytes(self, path, label="total"):
        # kept to avoid changing call-sites; no-op for mapping metrics
        return

    # ----------------------------
    # Transform utilities
    # ----------------------------
    @staticmethod
    def _pose_to_matrix(loc_xyz, rot_rpy_deg):
        x, y, z = loc_xyz
        roll, pitch, yaw = [np.deg2rad(v) for v in rot_rpy_deg]

        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)

        # R = Rz(yaw) * Ry(pitch) * Rx(roll)
        Rz = np.array([[cy, -sy, 0],
                       [sy,  cy, 0],
                       [ 0,   0, 1]], dtype=np.float64)
        Ry = np.array([[ cp, 0, sp],
                       [  0, 1,  0],
                       [-sp, 0, cp]], dtype=np.float64)
        Rx = np.array([[1,  0,   0],
                       [0, cr, -sr],
                       [0, sr,  cr]], dtype=np.float64)

        R = (Rz @ Ry @ Rx).astype(np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = np.array([x, y, z], dtype=np.float64)
        return T

    @staticmethod
    def _inv_T(T):
        R = T[:3, :3]
        t = T[:3, 3]
        Ti = np.eye(4, dtype=np.float64)
        Ti[:3, :3] = R.T
        Ti[:3, 3] = -R.T @ t
        return Ti

    @staticmethod
    def _rot_angle_deg(R):
        tr = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
        ang = np.arccos(tr)
        return float(np.rad2deg(ang))

    # ----------------------------
    # Coverage helpers (grid + Bresenham)
    # ----------------------------
    def _world_to_grid(self, x, y):
        res = self.grid_res_m
        return int(np.floor(x / res)), int(np.floor(y / res))

    @staticmethod
    def _bresenham_2d(x0, y0, x1, y1):
        cells = []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        while True:
            cells.append((x0, y0))
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy
        return cells

    # ----------------------------
    # Record per-frame info
    # ----------------------------
    def record_frame(self, frame_id, vehicle_transform_carla, lidar_points_local, lidar_sensor_transform_carla):
        """
        vehicle_transform_carla: carla.Transform of VEHICLE at this frame
        lidar_points_local: Nx3 points in LiDAR SENSOR frame (your saved lidar_points)
        lidar_sensor_transform_carla: carla.Transform of the LiDAR SENSOR actor
        """
        frame_id = int(frame_id)

        loc = vehicle_transform_carla.location
        rot = vehicle_transform_carla.rotation
        pose = np.array([loc.x, loc.y, loc.z, rot.roll, rot.pitch, rot.yaw], dtype=np.float64)

        with self._lock:
            self.poses[frame_id] = pose

        if lidar_points_local is None or lidar_points_local.shape[0] == 0:
            return

        pts = lidar_points_local
        if pts.shape[0] > self.max_points_per_frame:
            idx = np.random.choice(pts.shape[0], size=self.max_points_per_frame, replace=False)
            pts = pts[idx]

        # --- SENSOR origin in world for ray tracing ---
        s_loc = lidar_sensor_transform_carla.location
        ox, oy = float(s_loc.x), float(s_loc.y)
        gx0, gy0 = self._world_to_grid(ox, oy)

        # --- Convert local LiDAR points -> world using vehicle pose + sensor offset (translation only, like your setup) ---
        # LiDAR mounted at (0,0,2.5) with no rotation in this script.
        sensor_offset = np.array([0.0, 0.0, 2.5], dtype=np.float64)
        pts_vehicle = pts.astype(np.float64) + sensor_offset[None, :]

        T_wv = self._pose_to_matrix(pose[:3], pose[3:])
        pts_world = (T_wv[:3, :3] @ pts_vehicle.T).T + T_wv[:3, 3][None, :]

        with self._lock:
            self.geom_world_samples[frame_id] = pts_world.astype(np.float32)

        # --- Free-space explored via ray tracing in 2D grid ---
        for p_w in pts_world:
            gx1, gy1 = self._world_to_grid(float(p_w[0]), float(p_w[1]))
            ray = self._bresenham_2d(gx0, gy0, gx1, gy1)
            for c in ray[:-1]:
                self.free_cells.add(c)
            if ray:
                end = ray[-1]
                self.occupied_cells.add(end)
                self.occ_cell_counts[end] += 1

    # ----------------------------
    # Metric computations
    # ----------------------------
    def compute_rpe(self, stride=10):
        with self._lock:
            keys = sorted(self.poses.keys())
            poses = [self.poses[k] for k in keys]

        if len(poses) < (stride + 2):
            return None, None

        Ts = [self._pose_to_matrix(p[:3], p[3:]) for p in poses]

        trans_err = []
        rot_err = []
        for i in range(0, len(Ts) - stride - 1):
            dTi = self._inv_T(Ts[i]) @ Ts[i + stride]
            dTj = self._inv_T(Ts[i + 1]) @ Ts[i + 1 + stride]
            E = self._inv_T(dTi) @ dTj
            trans_err.append(float(np.linalg.norm(E[:3, 3])))
            rot_err.append(self._rot_angle_deg(E[:3, :3]))

        if not trans_err:
            return None, None

        return float(np.mean(trans_err)), float(np.mean(rot_err))

    def compute_coverage_pct(self):
        explored = self.free_cells | self.occupied_cells
        if not explored:
            return 0.0
        xs = [c[0] for c in explored]
        ys = [c[1] for c in explored]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        total_cells = max(1, (max_x - min_x + 1) * (max_y - min_y + 1))
        return float(100.0 * len(explored) / float(total_cells))

    def compute_density_cv(self, min_points_per_cell=5):
        if not self.occ_cell_counts:
            return None
        occ_counts = [c for c in self.occ_cell_counts.values() if c >= min_points_per_cell]
        if len(occ_counts) == 0:
            return None
        counts = np.array(occ_counts, dtype=np.float64)
        mu = float(np.mean(counts))
        sigma = float(np.std(counts))
        return float(sigma / mu) if mu > 1e-9 else None

    def compute_jaccard_overlap(self, voxel_m=1.0):
        with self._lock:
            keys = sorted(self.geom_world_samples.keys())
            samples = [self.geom_world_samples[k] for k in keys]

        if len(samples) < 10:
            return None

        n = len(samples)
        a0, a1 = 0, int(0.40 * n)
        b0, b1 = int(0.60 * n), n

        def voxelize(pts_list):
            vox = set()
            for pts in pts_list:
                if pts is None or pts.shape[0] == 0:
                    continue
                v = np.floor(pts.astype(np.float64) / voxel_m).astype(np.int64)
                for x, y, z in v:
                    vox.add((int(x), int(y), int(z)))
            return vox

        VA = voxelize(samples[a0:a1])
        VB = voxelize(samples[b0:b1])
        union = len(VA | VB)
        if union == 0:
            return None
        inter = len(VA & VB)
        return float(inter / union)

    # ----------------------------
    # Finalize + print
    # ----------------------------
    def finalize_and_print_accuracy(self):
        rpe_t, rpe_r = self.compute_rpe(stride=10)
        cov = self.compute_coverage_pct()
        dcv = self.compute_density_cv(min_points_per_cell=5)
        jac = self.compute_jaccard_overlap(voxel_m=1.0)

        def fmt(x, nd=6):
            if x is None:
                return "None"
            try:
                return f"{float(x):.{nd}f}"
            except Exception:
                return str(x)

        print("\n==================== FINAL MAPPING ACCURACY ====================", flush=True)
        print(f"📁 Output folder: {os.path.abspath(self.save_dir)}", flush=True)
        print(f"RPE_trans_m ↓      = {fmt(rpe_t)} m", flush=True)
        print(f"RPE_rot_deg ↓      = {fmt(rpe_r)} deg", flush=True)
        print(f"Coverage_% ↑       = {fmt(cov)} %", flush=True)
        print(f"Density_CV ↓       = {fmt(dcv)} (unitless)", flush=True)
        print(f"Jaccard_overlap ↑  = {fmt(jac)} (0–1)", flush=True)
        print("===============================================================\n", flush=True)

###################################
# CONFIG
###################################
SAVE_DIR = "dynamic_switch_run"
FRAME_DIR = os.path.join(SAVE_DIR, "frames")

WIDTH, HEIGHT = 1280, 720
FOV = 90.0
NUM_FRAMES = 4000
MAX_LIDAR_RANGE = 100.0

# Depth/Sem/RGB mount (must match mapper)
CAM_X, CAM_Y, CAM_Z = 1.5, 0.0, 1.7
CAM_PITCH = 0.0

# ✅ Dynamic speed settings (Traffic Manager)
# Negative = faster than limit, Positive = slower than limit
FUSION_SPEED_DIFF = -30   # faster
LIDAR_SPEED_DIFF  = +80   # slower

###################################
# Helpers
###################################
def reset_environment(world):
    for a in world.get_actors():
        if a.type_id.startswith(("vehicle.", "sensor.", "walker.")):
            try:
                a.destroy()
            except Exception:
                pass

    if os.path.exists(SAVE_DIR):
        shutil.rmtree(SAVE_DIR)
    os.makedirs(FRAME_DIR, exist_ok=True)

def decode_depth_meters(raw_bgra):
    r = raw_bgra[:, :, 2].astype(np.float32)
    g = raw_bgra[:, :, 1].astype(np.float32)
    b = raw_bgra[:, :, 0].astype(np.float32)
    depth_norm = (r + g*256.0 + b*256.0*256.0) / (256.0**3 - 1.0)
    return depth_norm * 1000.0

def encode_depth_meters_to_bgra(depth_m):
    depth_norm = np.clip(depth_m / 1000.0, 0.0, 1.0)
    val = np.round(depth_norm * (256.0**3 - 1.0)).astype(np.uint32)
    r = (val & 255).astype(np.uint8)
    g = ((val >> 8) & 255).astype(np.uint8)
    b = ((val >> 16) & 255).astype(np.uint8)

    out = np.zeros((depth_m.shape[0], depth_m.shape[1], 4), dtype=np.uint8)
    out[:, :, 0] = b
    out[:, :, 1] = g
    out[:, :, 2] = r
    out[:, :, 3] = 255
    return out

def semantic_palette():
    pal = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        pal[i] = [(i * 37) % 255, (i * 17) % 255, (i * 97) % 255]
    pal[0] = [0, 0, 0]
    return pal

PALETTE = semantic_palette()

def surface_from_rgb(rgb):
    return pygame.surfarray.make_surface(rgb.swapaxes(0, 1))

###################################
# Weather cues
###################################
def classify_weather(w: carla.WeatherParameters):
    rain = float(w.precipitation)
    cloud = float(w.cloudiness)
    fog = float(w.fog_density)

    if rain >= 5.0:
        return "RAINY_OR_WET"
    if cloud >= 20.0 or fog >= 20.0:
        return "CLOUDY"
    return "SUNNY"

def weather_factors(w: carla.WeatherParameters):
    rain = float(w.precipitation) / 100.0
    fog  = float(w.fog_density) / 100.0
    wet  = float(w.wetness) / 100.0
    clouds = float(w.cloudiness) / 100.0
    sun_alt = float(w.sun_altitude_angle)
    low_light = np.clip((15.0 - sun_alt) / 35.0, 0.0, 1.0)

    severity = (
        0.10 * clouds +
        0.55 * (fog ** 1.3) +
        0.45 * (rain ** 1.2) +
        0.25 * wet +
        0.55 * (low_light ** 1.5)
    )
    severity = float(np.clip(severity, 0.0, 1.0))
    return rain, fog, wet, clouds, low_light, severity

###################################
# Realistic degradations
###################################
def degrade_lidar(points_xyz, rain, fog, wet, severity, rng, max_range=100.0):
    if points_xyz.shape[0] == 0:
        return points_xyz.astype(np.float32)

    pts = points_xyz.astype(np.float32)
    dist = np.linalg.norm(pts, axis=1)
    dir_unit = pts / np.maximum(dist[:, None], 1e-6)

    beta = 0.015 + 0.060 * fog + 0.025 * rain + 0.010 * wet
    transmission = np.exp(-beta * dist)
    keep = rng.random(dist.shape[0]) < transmission
    pts, dist, dir_unit = pts[keep], dist[keep], dir_unit[keep]

    effective_range = max_range * (1.0 - 0.75 * (fog ** 1.2) - 0.25 * (rain ** 1.1))
    effective_range = np.clip(effective_range, 15.0, max_range)
    keep = dist < effective_range
    pts, dist, dir_unit = pts[keep], dist[keep], dir_unit[keep]

    sigma_r = 0.01 + 0.03 * severity + 0.05 * fog * (dist / max_range)
    noisy_dist = dist + rng.normal(0.0, sigma_r).astype(np.float32)
    noisy_dist = np.clip(noisy_dist, 0.5, effective_range)
    pts = dir_unit * noisy_dist[:, None]

    backscatter_strength = 0.25 * rain + 0.12 * fog
    n_false = int(pts.shape[0] * backscatter_strength * 0.06)
    if n_false > 0 and pts.shape[0] > 50:
        idx = rng.integers(0, pts.shape[0], size=n_false)
        dirs = dir_unit[idx]
        scale = 2.0 + 6.0 * rain + 2.0 * fog
        r_false = rng.exponential(scale=scale, size=n_false).astype(np.float32)
        r_false = np.clip(r_false, 0.7, 12.0)
        false_pts = dirs * r_false[:, None]
        jitter = (0.03 + 0.10 * rain) * rng.normal(0.0, 1.0, size=false_pts.shape).astype(np.float32)
        false_pts = false_pts + jitter
        pts = np.vstack([pts, false_pts]).astype(np.float32)

    return pts.astype(np.float32)

def degrade_depth(depth_m, rain, fog, wet, low_light, severity, rng, max_depth_nominal=80.0):
    depth = depth_m.copy().astype(np.float32)

    effective_max = max_depth_nominal * (1.0 - 0.80 * (fog ** 1.2))
    effective_max = np.clip(effective_max, 10.0, max_depth_nominal)
    depth[(depth > effective_max)] = 0.0

    d = np.clip(depth / max_depth_nominal, 0.0, 1.0)
    base_drop = 0.01 + 0.10 * rain + 0.18 * fog + 0.05 * wet
    p_drop = base_drop + (0.30 * fog + 0.18 * rain) * (d ** 1.3)
    p_drop += 0.10 * (low_light ** 1.5) * (d ** 1.0)
    drop_mask = (rng.random(depth.shape) < np.clip(p_drop, 0.0, 0.75))
    depth[drop_mask] = 0.0

    speckle_std = 0.002 + 0.015 * rain + 0.020 * fog + 0.008 * wet
    speckle = rng.normal(0.0, speckle_std, size=depth.shape).astype(np.float32)
    depth = depth * (1.0 + speckle)

    add_std = (0.01 + 0.06 * severity) * np.clip(depth, 0.0, max_depth_nominal) / max_depth_nominal
    depth = depth + rng.normal(0.0, add_std, size=depth.shape).astype(np.float32)
    depth = np.clip(depth, 0.0, max_depth_nominal)

    if rain > 0.10:
        n_streaks = int(10 + 50 * rain + 25 * severity)
        H, W = depth.shape
        for _ in range(n_streaks):
            x0 = rng.integers(0, W)
            w  = rng.integers(1, 4)
            y0 = rng.integers(0, H)
            h  = rng.integers(H // 6, H // 2)
            y1 = min(H, y0 + h)
            x1 = min(W, x0 + w)
            depth[y0:y1, x0:x1] = 0.0

    return depth

def degrade_semantic(sem_id, rain, fog, wet, low_light, severity, rng):
    sem = sem_id.copy().astype(np.uint8)
    confusion_pairs = {
        7: 8, 8: 7,
        1: 11, 11: 1,
        9: 22, 22: 9,
        6: 7,
        12: 18, 18: 12,
        14: 22,
    }

    p_drop = 0.003 + 0.06 * rain + 0.08 * fog + 0.02 * wet + 0.18 * (low_light ** 1.4)
    p_drop = float(np.clip(p_drop, 0.0, 0.55))
    drop = rng.random(sem.shape) < p_drop
    sem[drop] = rng.choice([0, 3], size=int(drop.sum()), replace=True).astype(np.uint8)

    p_conf = 0.002 + 0.04 * rain + 0.05 * fog + 0.02 * wet + 0.20 * (low_light ** 1.6)
    p_conf = float(np.clip(p_conf, 0.0, 0.45))
    conf = rng.random(sem.shape) < p_conf
    if conf.any():
        vals = sem[conf]
        mapped = vals.copy()
        for k, v in confusion_pairs.items():
            mapped[vals == k] = v
        sem[conf] = mapped

    return sem.astype(np.uint8)

###################################
def clear_queue(q: queue.Queue, max_drop=300):
    while max_drop > 0:
        try:
            q.get_nowait()
            max_drop -= 1
        except queue.Empty:
            break

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH * 2, HEIGHT))
    pygame.display.set_caption("Dynamic Switching | LiDAR mode: RGB (left) | Fusion mode: Sem (left) + Depth (right)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 18)

    client = carla.Client("localhost", 2000)
    client.set_timeout(20.0)
    world = client.get_world()
    bp_lib = world.get_blueprint_library()

    reset_environment(world)

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    spawn = world.get_map().get_spawn_points()[0]
    vehicle = world.spawn_actor(bp_lib.filter("vehicle.tesla.model3")[0], spawn)

    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(42)

    vehicle.set_autopilot(True, tm.get_port())
    tm.ignore_lights_percentage(vehicle, 100)
    tm.ignore_signs_percentage(vehicle, 100)
    tm.ignore_vehicles_percentage(vehicle, 100)
    tm.auto_lane_change(vehicle, False)

    tm.vehicle_percentage_speed_difference(vehicle, FUSION_SPEED_DIFF)

    # Metrics (mapping accuracy only)
    metrics = RunMetrics(SAVE_DIR)

    # Sensors
    lidar_bp = bp_lib.find("sensor.lidar.ray_cast")
    lidar_bp.set_attribute("range", str(MAX_LIDAR_RANGE))
    lidar_bp.set_attribute("channels", "32")
    lidar_bp.set_attribute("points_per_second", "150000")
    lidar_bp.set_attribute("rotation_frequency", "10")
    lidar = world.spawn_actor(lidar_bp, carla.Transform(carla.Location(z=2.5)), attach_to=vehicle)

    depth_bp = bp_lib.find("sensor.camera.depth")
    sem_bp = bp_lib.find("sensor.camera.semantic_segmentation")
    rgb_bp = bp_lib.find("sensor.camera.rgb")
    for bp in (depth_bp, sem_bp, rgb_bp):
        bp.set_attribute("image_size_x", str(WIDTH))
        bp.set_attribute("image_size_y", str(HEIGHT))
        bp.set_attribute("fov", str(FOV))
        bp.set_attribute("sensor_tick", "0.0")

    cam_tf = carla.Transform(carla.Location(x=CAM_X, y=CAM_Y, z=CAM_Z), carla.Rotation(pitch=CAM_PITCH))
    depth_cam = world.spawn_actor(depth_bp, cam_tf, attach_to=vehicle)
    sem_cam = world.spawn_actor(sem_bp, cam_tf, attach_to=vehicle)
    rgb_cam = world.spawn_actor(rgb_bp, cam_tf, attach_to=vehicle)

    qL, qD, qS, qR = queue.Queue(), queue.Queue(), queue.Queue(), queue.Queue()

    active = {"lidar": True, "depth": False, "sem": False, "rgb": True}

    def lidar_cb(data):
        if active["lidar"]:
            qL.put(data)

    def depth_cb(data):
        if active["depth"]:
            qD.put(data)

    def sem_cb(data):
        if active["sem"]:
            qS.put(data)

    def rgb_cb(data):
        if active["rgb"]:
            qR.put(data)

    lidar.listen(lidar_cb)
    depth_cam.listen(depth_cb)
    sem_cam.listen(sem_cb)
    rgb_cam.listen(rgb_cb)

    print("✅ Dynamic switching collection started.", flush=True)
    print(f"   FUSION speed diff: {FUSION_SPEED_DIFF} (faster) | LIDAR speed diff: {LIDAR_SPEED_DIFF} (slower)", flush=True)
    print("   SUNNY -> FUSION (LiDAR+Depth+Sem), UI shows Sem+Depth", flush=True)
    print("   CLOUDY/RAINY -> LIDAR ONLY, UI shows RGB (and car slows down)", flush=True)
    print("🛑 Stop anytime with window close (X) or Ctrl+C — mapping metrics will still print.\n", flush=True)

    last_mode = None
    saved = 0

    try:
        while saved < NUM_FRAMES:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    raise KeyboardInterrupt

            world.tick()
            metrics.tick(active)

            w = world.get_weather()
            cue = classify_weather(w)
            mode = "FUSION" if cue == "SUNNY" else "LIDAR_ONLY"

            # Switch logical sensors AND speed when mode changes
            if mode != last_mode:
                if mode == "FUSION":
                    active["lidar"] = True
                    active["depth"] = True
                    active["sem"] = True
                    active["rgb"] = False
                    clear_queue(qR)
                    tm.vehicle_percentage_speed_difference(vehicle, FUSION_SPEED_DIFF)
                else:
                    active["lidar"] = True
                    active["depth"] = False
                    active["sem"] = False
                    active["rgb"] = True
                    clear_queue(qD); clear_queue(qS)
                    tm.vehicle_percentage_speed_difference(vehicle, LIDAR_SPEED_DIFF)

                clear_queue(qL)
                last_mode = mode

            rain, fog, wet, clouds, low_light, severity = weather_factors(w)

            if mode == "LIDAR_ONLY":
                try:
                    L = qL.get(timeout=0.6)
                except queue.Empty:
                    screen.fill((0, 0, 0))
                    screen.blit(font.render("Waiting for LiDAR...", True, (255,255,255)), (10, 10))
                    pygame.display.flip()
                    clock.tick(60)
                    continue

                metrics.frame_start()

                frame = L.frame
                rng = np.random.default_rng(seed=(frame * 1009 + 42))

                rawL = np.frombuffer(L.raw_data, dtype=np.float32).reshape(-1, 4)
                lidar_pts_deg = degrade_lidar(rawL[:, :3], rain, fog, wet, severity, rng, max_range=MAX_LIDAR_RANGE)

                # latest RGB for UI
                R = None
                try:
                    while True:
                        R = qR.get_nowait()
                except queue.Empty:
                    pass

                if R is not None:
                    arr = np.frombuffer(R.raw_data, dtype=np.uint8).reshape(HEIGHT, WIDTH, 4)
                    rgb = arr[:, :, :3][:, :, ::-1]
                    screen.blit(surface_from_rgb(rgb), (0, 0))
                else:
                    screen.fill((0, 0, 0))

                pygame.draw.rect(screen, (0, 0, 0), (WIDTH, 0, WIDTH, HEIGHT))

                tr = vehicle.get_transform()
                loc, rot = tr.location, tr.rotation

                out_path = os.path.join(FRAME_DIR, f"frame_{frame:06d}.npz")
                np.savez_compressed(
                    out_path,
                    mode=np.array([0], dtype=np.int32),
                    lidar_points=lidar_pts_deg.astype(np.float32),
                    location=np.array([loc.x, loc.y, loc.z], dtype=np.float32),
                    rotation=np.array([rot.roll, rot.pitch, rot.yaw], dtype=np.float32),
                    weather=np.array([rain, fog, wet, clouds, low_light, severity], dtype=np.float32),
                )

                # record for mapping accuracy (does not change saving)
                metrics.record_frame(frame, tr, lidar_pts_deg, lidar.get_transform())

                txt = f"MODE={mode} cue={cue} sev={severity:.2f} | TM speed diff={LIDAR_SPEED_DIFF}"
                screen.blit(font.render(txt, True, (255,255,255)), (10, 10))
                pygame.display.flip()

                saved += 1
                metrics.frames_saved = saved
                metrics.frame_end()

            else:
                L = D = S = None
                start = time.time()
                while time.time() - start < 1.0:
                    try:
                        if L is None: L = qL.get(timeout=0.05)
                        if D is None: D = qD.get(timeout=0.05)
                        if S is None: S = qS.get(timeout=0.05)
                    except queue.Empty:
                        continue

                    fr = max(L.frame, D.frame, S.frame)
                    if L.frame < fr: L = None
                    if D.frame < fr: D = None
                    if S.frame < fr: S = None
                    if L is not None and D is not None and S is not None and (L.frame == D.frame == S.frame):
                        break

                if L is None or D is None or S is None:
                    screen.fill((0, 0, 0))
                    screen.blit(font.render("Waiting for Fusion sensors...", True, (255,255,255)), (10, 10))
                    pygame.display.flip()
                    clock.tick(60)
                    continue

                metrics.frame_start()

                frame = L.frame
                rng = np.random.default_rng(seed=(frame * 1009 + 42))

                rawL = np.frombuffer(L.raw_data, dtype=np.float32).reshape(-1, 4)
                lidar_pts_deg = degrade_lidar(rawL[:, :3], rain, fog, wet, severity, rng, max_range=MAX_LIDAR_RANGE)

                depth_raw = np.frombuffer(D.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4)
                depth_m = decode_depth_meters(depth_raw)
                depth_m_deg = degrade_depth(depth_m, rain, fog, wet, low_light, severity, rng, max_depth_nominal=80.0)
                depth_bgra_deg = encode_depth_meters_to_bgra(depth_m_deg)

                sem_raw = np.frombuffer(S.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4)
                sem_id = sem_raw[:, :, 2].astype(np.uint8)
                sem_id_deg = degrade_semantic(sem_id, rain, fog, wet, low_light, severity, rng)
                sem_bgra_deg = sem_raw.copy()
                sem_bgra_deg[:, :, 2] = sem_id_deg

                tr = vehicle.get_transform()
                loc, rot = tr.location, tr.rotation

                out_path = os.path.join(FRAME_DIR, f"frame_{frame:06d}.npz")
                np.savez_compressed(
                    out_path,
                    mode=np.array([1], dtype=np.int32),
                    lidar_points=lidar_pts_deg.astype(np.float32),
                    depth_bgra=depth_bgra_deg.astype(np.uint8),
                    sem_bgra=sem_bgra_deg.astype(np.uint8),
                    location=np.array([loc.x, loc.y, loc.z], dtype=np.float32),
                    rotation=np.array([rot.roll, rot.pitch, rot.yaw], dtype=np.float32),
                    weather=np.array([rain, fog, wet, clouds, low_light, severity], dtype=np.float32),
                )

                # record for mapping accuracy (does not change saving)
                metrics.record_frame(frame, tr, lidar_pts_deg, lidar.get_transform())

                sem_rgb = PALETTE[sem_id_deg]
                dm = np.clip(depth_m_deg, 1.0, 80.0)
                dn = ((dm - 1.0) / (80.0 - 1.0) * 255).astype(np.uint8)
                depth_rgb = np.stack([dn]*3, axis=2)

                screen.blit(surface_from_rgb(sem_rgb), (0, 0))
                screen.blit(surface_from_rgb(depth_rgb), (WIDTH, 0))
                txt = f"MODE={mode} cue={cue} sev={severity:.2f} | TM speed diff={FUSION_SPEED_DIFF}"
                screen.blit(font.render(txt, True, (255,255,255)), (10, 10))
                pygame.display.flip()

                saved += 1
                metrics.frames_saved = saved
                metrics.frame_end()

            if saved % 100 == 0:
                print(f"  saved {saved}/{NUM_FRAMES} | MODE={mode} cue={cue} sev={severity:.2f}", flush=True)

            clock.tick(60)

    except KeyboardInterrupt:
        print("\n🛑 Stopping early (KeyboardInterrupt / window close). Computing mapping metrics...", flush=True)

    finally:
        # ✅ Print metrics FIRST (reliably), then cleanup.
        try:
            metrics.finalize_and_print_accuracy()
        except Exception as ex:
            print(f"\n⚠️ Mapping metrics compute/print failed: {ex}", flush=True)

        print("🧹 Cleaning up...", flush=True)
        for s in (lidar, depth_cam, sem_cam, rgb_cam):
            try: s.stop()
            except: pass
        for a in (lidar, depth_cam, sem_cam, rgb_cam, vehicle):
            try: a.destroy()
            except: pass

        settings = world.get_settings()
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)

        pygame.quit()
        print("✅ Done", flush=True)

if __name__ == "__main__":
    main()
