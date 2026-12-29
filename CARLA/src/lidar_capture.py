#!/usr/bin/env python3
import carla
import pygame
import numpy as np
import os
import shutil
import time
import threading
from collections import defaultdict

###################################
# ACCURACY METRICS LOGGER (mapping accuracy only)
###################################
class RunMetrics:
    """
    Computes mapping-accuracy-style metrics at the end (prints even on early stop):
      1) RPE_trans_m (↓)
      2) RPE_rot_deg (↓)
      3) Coverage_% (↑)  [free-space explored coverage via ray tracing]
      4) Density_CV (↓)
      5) Jaccard_overlap (↑)
    """

    def __init__(self, save_dir):
        self.save_dir = save_dir

        # frame_id -> pose (x,y,z, roll,pitch,yaw)
        self.poses = {}
        self.frames_saved = 0

        # geometry samples (world-frame) per frame (bounded)
        self.max_points_per_frame = 6000
        self.geom_world_samples = {}

        # coverage bookkeeping (free-space explored)
        self.grid_res_m = 1.0
        self.free_cells = set()
        self.occupied_cells = set()
        self.occ_cell_counts = defaultdict(int)

        # Timing placeholders (not printed)
        self._start_wall = time.time()
        self._frame_t0 = None
        self._lock = threading.Lock()

    def frame_start(self):
        self._frame_t0 = time.perf_counter()

    def frame_end(self):
        self._frame_t0 = None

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
    def record_frame(self, frame_id, transform_carla, points_lidar_local):
        """
        transform_carla: carla.Transform of VEHICLE at this frame
        points_lidar_local: Nx3 points in LiDAR sensor frame (as saved)
        """
        frame_id = int(frame_id)

        with self._lock:
            loc = transform_carla.location
            rot = transform_carla.rotation
            pose = np.array([loc.x, loc.y, loc.z, rot.roll, rot.pitch, rot.yaw], dtype=np.float64)
            self.poses[frame_id] = pose

        if points_lidar_local is None or points_lidar_local.shape[0] == 0:
            return

        pts = points_lidar_local
        if pts.shape[0] > self.max_points_per_frame:
            idx = np.random.choice(pts.shape[0], size=self.max_points_per_frame, replace=False)
            pts = pts[idx]

        # sensor->vehicle (translation only; LiDAR mounted at z=2.5 in your script)
        sensor_offset = np.array([0.0, 0.0, 2.5], dtype=np.float64)
        pts_vehicle = pts.astype(np.float64) + sensor_offset[None, :]

        # vehicle->world
        T_wv = self._pose_to_matrix(pose[:3], pose[3:])
        pts_world = (T_wv[:3, :3] @ pts_vehicle.T).T + T_wv[:3, 3][None, :]

        with self._lock:
            self.geom_world_samples[frame_id] = pts_world.astype(np.float32)

        # --- Free-space explored coverage via ray tracing (1m grid) ---
        ox, oy = float(pose[0]), float(pose[1])
        gx0, gy0 = self._world_to_grid(ox, oy)

        for p in pts_world:
            gx1, gy1 = self._world_to_grid(float(p[0]), float(p[1]))
            ray = self._bresenham_2d(gx0, gy0, gx1, gy1)
            for c in ray[:-1]:
                self.free_cells.add(c)
            if ray:
                end = ray[-1]
                self.occupied_cells.add(end)
                self.occ_cell_counts[end] += 1
        # ------------------------------------------------------------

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

        print("\n==================== FINAL MAPPING ACCURACY (LIDAR) ====================", flush=True)
        print(f"Data folder -> {os.path.abspath(self.save_dir)}", flush=True)
        print(f"RPE_trans_m ↓      = {fmt(rpe_t)} m", flush=True)
        print(f"RPE_rot_deg ↓      = {fmt(rpe_r)} deg", flush=True)
        print(f"Coverage_% ↑       = {fmt(cov)} %", flush=True)
        print(f"Density_CV ↓       = {fmt(dcv)} (unitless)", flush=True)
        print(f"Jaccard_overlap ↑  = {fmt(jac)} (0–1)", flush=True)
        print("=======================================================================\n", flush=True)


###################################
# CONFIG (UNCHANGED)
###################################
SAVE_DIR = "lidar_frames"
WIDTH, HEIGHT = 1280, 720
FIXED_SPEED = 30.0  # km/h
NUM_FRAMES = 2000
WAYPOINT_DISTANCE = 5.0  # meters
MAX_LIDAR_RANGE = 100.0

###################################
# CLEAN EVERYTHING
###################################
def reset_environment(world):
    for actor in world.get_actors():
        if actor.type_id.startswith(("vehicle.", "sensor.", "walker.")):
            try:
                actor.destroy()
            except Exception:
                pass

    if os.path.exists(SAVE_DIR):
        shutil.rmtree(SAVE_DIR)
    os.makedirs(SAVE_DIR, exist_ok=True)

###################################
# FIXED SPAWN
###################################
def get_fixed_spawn(world, bp_lib):
    spawn_transform = world.get_map().get_spawn_points()[0]
    vehicle_bp = bp_lib.filter("vehicle.tesla.model3")[0]

    for v in world.get_actors().filter("vehicle.*"):
        if v.get_transform().location.distance(spawn_transform.location) < 2.0:
            v.destroy()

    return world.spawn_actor(vehicle_bp, spawn_transform)

###################################
# ROUTE (UNCHANGED – you aren’t using it downstream)
###################################
def get_route(world):
    return [wp for wp in world.get_map().generate_waypoints(WAYPOINT_DISTANCE) if not wp.is_intersection][:200]

###################################
# WEATHER -> LIDAR SEVERITY
###################################
def compute_weather_severity(weather):
    rain = float(weather.precipitation) / 100.0
    fog  = float(weather.fog_density) / 100.0
    wet  = float(weather.wetness) / 100.0
    clouds = float(weather.cloudiness) / 100.0

    sev = 1.0 - np.exp(-(4.0*fog + 2.2*rain + 1.2*wet + 0.6*clouds))
    return float(np.clip(sev, 0.0, 1.0)), rain, fog, wet, clouds

###################################
# MAIN
###################################
def main():
    pygame.init()
    display = pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()

    client = carla.Client("localhost", 2000)
    client.set_timeout(15.0)
    world = client.get_world()

    reset_environment(world)

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    bp_lib = world.get_blueprint_library()

    vehicle = get_fixed_spawn(world, bp_lib)
    get_route(world)

    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    vehicle.set_autopilot(True, tm.get_port())
    tm.ignore_lights_percentage(vehicle, 100)
    tm.ignore_signs_percentage(vehicle, 100)
    tm.ignore_vehicles_percentage(vehicle, 100)
    tm.vehicle_percentage_speed_difference(vehicle, 100 - FIXED_SPEED)

    # Camera for view
    camera_bp = bp_lib.find("sensor.camera.rgb")
    camera_bp.set_attribute("image_size_x", str(WIDTH))
    camera_bp.set_attribute("image_size_y", str(HEIGHT))

    camera = world.spawn_actor(
        camera_bp,
        carla.Transform(carla.Location(x=-6, z=3), carla.Rotation(pitch=-15)),
        attach_to=vehicle
    )

    image_surface = None
    def camera_callback(image):
        nonlocal image_surface
        arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(HEIGHT, WIDTH, 4)
        image_surface = pygame.surfarray.make_surface(arr[:, :, :3][:, :, ::-1].swapaxes(0, 1))
    camera.listen(camera_callback)

    # Metrics (mapping accuracy only)
    metrics = RunMetrics(SAVE_DIR)

    # LiDAR
    lidar_bp = bp_lib.find("sensor.lidar.ray_cast")
    lidar_bp.set_attribute("range", str(MAX_LIDAR_RANGE))
    lidar_bp.set_attribute("channels", "32")
    lidar_bp.set_attribute("points_per_second", "150000")
    lidar_bp.set_attribute("rotation_frequency", "10")

    lidar = world.spawn_actor(lidar_bp, carla.Transform(carla.Location(z=2.5)), attach_to=vehicle)
    rng = np.random.default_rng(42)

    def lidar_callback(data):
        metrics.frame_start()

        transform = vehicle.get_transform()
        raw = np.frombuffer(data.raw_data, dtype=np.float32).reshape(-1, 4)
        points = raw[:, :3]

        weather = world.get_weather()
        severity, rain, fog, wet, clouds = compute_weather_severity(weather)

        if points.shape[0] == 0:
            metrics.frame_end()
            return

        dist = np.linalg.norm(points, axis=1)
        dir_unit = points / np.maximum(dist[:, None], 1e-6)

        beta = 0.015 + 0.060 * fog + 0.025 * rain + 0.010 * wet
        transmission = np.exp(-beta * dist)
        keep = rng.random(dist.shape[0]) < transmission
        points = points[keep]; dist = dist[keep]; dir_unit = dir_unit[keep]

        effective_range = MAX_LIDAR_RANGE * (1.0 - 0.75 * (fog ** 1.2) - 0.25 * (rain ** 1.1))
        effective_range = np.clip(effective_range, 15.0, MAX_LIDAR_RANGE)
        keep = dist < effective_range
        points = points[keep]; dist = dist[keep]; dir_unit = dir_unit[keep]

        sigma_r = 0.01 + 0.03 * severity + 0.05 * fog * (dist / MAX_LIDAR_RANGE)
        noisy_dist = dist + rng.normal(0.0, sigma_r).astype(np.float32)
        noisy_dist = np.clip(noisy_dist, 0.5, effective_range)
        points = dir_unit * noisy_dist[:, None]

        backscatter_strength = 0.0
        if rain > 0.05 or fog > 0.05:
            backscatter_strength = 0.25 * rain + 0.12 * fog

        n_false = int(points.shape[0] * backscatter_strength * 0.06)
        if n_false > 0 and points.shape[0] > 50:
            idx = rng.integers(0, points.shape[0], size=n_false)
            dirs = dir_unit[idx]
            scale = 2.0 + 6.0 * rain + 2.0 * fog
            r_false = rng.exponential(scale=scale, size=n_false).astype(np.float32)
            r_false = np.clip(r_false, 0.7, 12.0)
            false_pts = dirs * r_false[:, None]
            jitter = (0.03 + 0.10 * rain) * rng.normal(0.0, 1.0, size=false_pts.shape).astype(np.float32)
            false_pts = false_pts + jitter
            points = np.vstack([points, false_pts])

        out_path = f"{SAVE_DIR}/frame_{data.frame:06d}.npz"
        np.savez(
            out_path,
            points=points.astype(np.float32),
            weather_severity=np.float32(severity),
            location=[transform.location.x, transform.location.y, transform.location.z],
            rotation=[transform.rotation.roll, transform.rotation.pitch, transform.rotation.yaw],
            weather=[rain, fog, wet, clouds]
        )

        # Record info for end-of-run accuracy metrics (no behavior change)
        metrics.record_frame(data.frame, transform, points)

        metrics.frames_saved += 1
        metrics.frame_end()

    lidar.listen(lidar_callback)

    print("🌧️ Weather-degraded LiDAR running (surroundings degrade realistically)", flush=True)
    print(f"📁 Output folder: {os.path.abspath(SAVE_DIR)}", flush=True)
    print("🛑 Stop anytime with window close (X) or Ctrl+C — mapping metrics will still print.\n", flush=True)

    tick_count = 0
    try:
        for _ in range(NUM_FRAMES):
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    raise KeyboardInterrupt

            world.tick()

            tick_count += 1
            if tick_count % 200 == 0:
                print(f"[progress] ticks={tick_count} frames_saved={metrics.frames_saved}/{NUM_FRAMES}", flush=True)

            clock.tick(60)
            if image_surface is not None:
                display.blit(image_surface, (0, 0))
                pygame.display.flip()

    except KeyboardInterrupt:
        print("\n🛑 Stopping early (KeyboardInterrupt / window close). Computing mapping metrics...", flush=True)

    finally:
        # Print metrics FIRST (so they still print even if cleanup throws)
        try:
            metrics.finalize_and_print_accuracy()
        except Exception as ex:
            print(f"\n⚠️ Mapping metrics compute/print failed: {ex}", flush=True)

        # Cleanup (unchanged)
        try: lidar.stop()
        except: pass
        try: camera.stop()
        except: pass
        for a in [lidar, camera, vehicle]:
            try:
                a.destroy()
            except Exception:
                pass

        pygame.quit()
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)

        print("✅ Done", flush=True)

if __name__ == "__main__":
    main()
