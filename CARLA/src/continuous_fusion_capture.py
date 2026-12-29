#!/usr/bin/env python3
import os
import shutil
import queue
import time
import json
from collections import defaultdict

import numpy as np
import pygame
import carla

###################################
# CONFIG (keep consistent)
###################################
SAVE_DIR = "fusion_weather"
FRAME_DIR = os.path.join(SAVE_DIR, "frames")
ACC_METRICS_JSON = os.path.join(SAVE_DIR, "mapping_accuracy_metrics.json")

WIDTH, HEIGHT = 1280, 720
FOV = 90.0
NUM_FRAMES = 2000
MAX_LIDAR_RANGE = 100.0

CAM_X, CAM_Y, CAM_Z = 1.5, 0.0, 1.7
CAM_PITCH = 0.0

# Mapping accuracy metric params
GRID_RES = 1.0         # 1m grid cells
VOXEL_RES = 1.0        # 1m voxels for Jaccard
RPE_STRIDE = 10        # frames stride for relative pose error
MIN_PTS_PER_CELL = 5   # "occupied" threshold for Coverage_% and Density_CV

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
    depth_norm = (r + g * 256.0 + b * 256.0 * 256.0) / (256.0**3 - 1.0)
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
# Degradations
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
    confusion_pairs = {7: 8, 8: 7, 1: 11, 11: 1, 9: 22, 22: 9, 6: 7, 12: 18, 18: 12, 14: 22}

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
# Mapping accuracy: geometry helpers
###################################
def world_to_grid(x, y, res=GRID_RES):
    return int(np.floor(x / res)), int(np.floor(y / res))

def world_to_voxel(x, y, z, res=VOXEL_RES):
    return (int(np.floor(x / res)),
            int(np.floor(y / res)),
            int(np.floor(z / res)))

def bresenham_2d(x0, y0, x1, y1):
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

def rotmat_from_rpy_deg(roll, pitch, yaw):
    r = np.deg2rad(roll)
    p = np.deg2rad(pitch)
    y = np.deg2rad(yaw)
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)

    Rx = np.array([[1, 0, 0],
                   [0, cr, -sr],
                   [0, sr,  cr]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp],
                   [0, 1, 0],
                   [-sp, 0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0],
                   [sy,  cy, 0],
                   [0,    0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx

def pose_matrix(loc_xyz, rpy_deg):
    R = rotmat_from_rpy_deg(rpy_deg[0], rpy_deg[1], rpy_deg[2])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3,  3] = np.array(loc_xyz, dtype=np.float64)
    return T

def inv_T(T):
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3, :3] = R.T
    Ti[:3, 3]  = -R.T @ t
    return Ti

def relative_transform(Ta, Tb):
    return inv_T(Ta) @ Tb

def rot_angle_deg_from_R(R):
    tr = float(np.trace(R))
    c = (tr - 1.0) / 2.0
    c = float(np.clip(c, -1.0, 1.0))
    return float(np.rad2deg(np.arccos(c)))

###################################
# FIX: transform LiDAR sensor points to WORLD using full rotation+translation
###################################
def transform_points_sensor_to_world(points_sensor_xyz, sensor_transform: carla.Transform):
    """
    points_sensor_xyz: Nx3 in LiDAR SENSOR frame (CARLA)
    sensor_transform:  carla.Transform of the LiDAR actor in WORLD frame
    returns: Nx3 in WORLD frame
    """
    if points_sensor_xyz is None or points_sensor_xyz.size == 0:
        return np.zeros((0, 3), dtype=np.float32)

    # CARLA provides a 4x4 matrix for a Transform
    Tws = np.array(sensor_transform.get_matrix(), dtype=np.float64)  # world_from_sensor
    pts = points_sensor_xyz.astype(np.float64)

    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    pts_h = np.hstack([pts, ones])  # Nx4
    pts_w_h = (Tws @ pts_h.T).T     # Nx4
    pts_w = pts_w_h[:, :3]
    return pts_w.astype(np.float32)

###################################
# MappingAccuracy collector
###################################
class MappingAccuracy:
    def __init__(self):
        self.poses_T = []  # list of 4x4 vehicle/world pose
        self.frames = []

        # free-space explored (2D grid)
        self.free_cells = set()
        self.occ_cells = set()

        # endpoint cell hit counts for Density_CV
        self.cell_counts = defaultdict(int)

        # submap voxel sets
        self.early_vox = set()
        self.late_vox = set()

    def add_pose(self, frame_id, loc, rot_rpy):
        self.frames.append(int(frame_id))
        self.poses_T.append(pose_matrix(loc, rot_rpy))

    def add_lidar_geometry_world(self, lidar_world_tf: carla.Transform, points_world_xyz, use_early):
        """
        lidar_world_tf: lidar.get_transform() in WORLD (origin for raytracing)
        points_world_xyz: Nx3 WORLD points
        """
        if points_world_xyz is None or points_world_xyz.size == 0:
            return

        sx = float(lidar_world_tf.location.x)
        sy = float(lidar_world_tf.location.y)
        sz = float(lidar_world_tf.location.z)
        gx0, gy0 = world_to_grid(sx, sy)

        pts = points_world_xyz
        # free-space explored + endpoint occupancy + voxel sets
        for p in pts:
            wx, wy, wz = float(p[0]), float(p[1]), float(p[2])

            gx1, gy1 = world_to_grid(wx, wy)
            ray_cells = bresenham_2d(gx0, gy0, gx1, gy1)
            if len(ray_cells) >= 2:
                for c in ray_cells[:-1]:
                    self.free_cells.add(c)
                end_cell = ray_cells[-1]
            else:
                end_cell = (gx1, gy1)

            self.occ_cells.add(end_cell)
            self.cell_counts[end_cell] += 1

            vox = world_to_voxel(wx, wy, wz)
            if use_early:
                self.early_vox.add(vox)
            else:
                self.late_vox.add(vox)

    def finalize(self):
        n = len(self.poses_T)

        # -------- RPE (relative pose error over fixed stride) --------
        if n > (RPE_STRIDE + 1):
            trans_errs = []
            rot_errs = []
            for i in range(n - RPE_STRIDE - 1):
                T_i = self.poses_T[i]
                T_ik = self.poses_T[i + RPE_STRIDE]
                T_ip1 = self.poses_T[i + 1]
                T_ip1k = self.poses_T[i + RPE_STRIDE + 1]

                d_i = relative_transform(T_i, T_ik)
                d_ip1 = relative_transform(T_ip1, T_ip1k)
                e = relative_transform(d_i, d_ip1)

                trans_errs.append(float(np.linalg.norm(e[:3, 3])))
                rot_errs.append(rot_angle_deg_from_R(e[:3, :3]))

            RPE_trans_m = float(np.mean(trans_errs)) if trans_errs else None
            RPE_rot_deg = float(np.mean(rot_errs)) if rot_errs else None
        else:
            RPE_trans_m = None
            RPE_rot_deg = None

        # -------- Coverage_% (occupied geom cells in explored extent) --------
        explored = self.free_cells | self.occ_cells
        if explored:
            xs = [c[0] for c in explored]
            ys = [c[1] for c in explored]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            extent_cells = max(1, (max_x - min_x + 1) * (max_y - min_y + 1))
        else:
            extent_cells = 1

        occ_enough = {c for c, cnt in self.cell_counts.items() if cnt >= MIN_PTS_PER_CELL}
        Coverage_pct = 100.0 * (len(occ_enough) / float(extent_cells)) if extent_cells > 0 else 0.0

        # -------- Density_CV --------
        counts = np.array([cnt for cnt in self.cell_counts.values() if cnt >= MIN_PTS_PER_CELL], dtype=np.float64)
        if counts.size >= 2 and float(np.mean(counts)) > 0:
            Density_CV = float(np.std(counts) / np.mean(counts))
        elif counts.size == 1:
            Density_CV = 0.0
        else:
            Density_CV = None

        # -------- Jaccard_overlap (early vs late voxels) --------
        A = self.early_vox
        B = self.late_vox
        if len(A) == 0 and len(B) == 0:
            Jaccard_overlap = None
        else:
            inter = len(A & B)
            uni = len(A | B)
            Jaccard_overlap = float(inter / uni) if uni > 0 else None

        out = {
            "frames_used": n,
            "RPE_stride_frames": RPE_STRIDE,
            "RPE_trans_m": RPE_trans_m,
            "RPE_rot_deg": RPE_rot_deg,
            "Coverage_pct": float(Coverage_pct),
            "Density_CV": Density_CV,
            "Jaccard_overlap": Jaccard_overlap,
            "grid_res_m": GRID_RES,
            "voxel_res_m": VOXEL_RES,
            "min_pts_per_cell": MIN_PTS_PER_CELL,
            "debug": {
                "early_voxels": int(len(self.early_vox)),
                "late_voxels": int(len(self.late_vox)),
                "intersection_voxels": int(len(self.early_vox & self.late_vox)),
                "union_voxels": int(len(self.early_vox | self.late_vox)),
            }
        }
        return out

def print_mapping_accuracy(out, json_path):
    def fmt(x, nd=6):
        if x is None:
            return "None"
        if isinstance(x, (int, np.integer)):
            return str(int(x))
        try:
            return f"{float(x):.{nd}f}"
        except Exception:
            return str(x)

    print("\n==================== FINAL MAPPING ACCURACY ====================", flush=True)
    print(f"Saved mapping metrics JSON -> {json_path}", flush=True)
    print(f"frames_used: {out.get('frames_used')}", flush=True)
    print(f"RPE_stride_frames: {out.get('RPE_stride_frames')}", flush=True)

    print("\n1) RPE_trans_m ↓", flush=True)
    print(f"   RPE_trans_m: {fmt(out.get('RPE_trans_m'))} m", flush=True)

    print("\n2) RPE_rot_deg ↓", flush=True)
    print(f"   RPE_rot_deg: {fmt(out.get('RPE_rot_deg'))} deg", flush=True)

    print("\n3) Coverage_% ↑", flush=True)
    print(f"   Coverage_% (occupied geom): {fmt(out.get('Coverage_pct'), 3)} %", flush=True)

    print("\n4) Density_CV ↓", flush=True)
    print(f"   Density_CV: {fmt(out.get('Density_CV'))} (std/mean)", flush=True)

    print("\n5) Jaccard_overlap ↑", flush=True)
    print(f"   Jaccard_overlap: {fmt(out.get('Jaccard_overlap'))} (0..1)", flush=True)

    dbg = out.get("debug", {})
    if dbg:
        print("\n(debug)", flush=True)
        for k in ["early_voxels", "late_voxels", "intersection_voxels", "union_voxels"]:
            if k in dbg:
                print(f"  {k}: {dbg[k]}", flush=True)

    print("===============================================================\n", flush=True)

###################################
def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Fusion collection (RGB view)")
    clock = pygame.time.Clock()

    client = carla.Client("localhost", 2000)
    client.set_timeout(15.0)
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
    tm.vehicle_percentage_speed_difference(vehicle, -30)

    # Mapping accuracy collector
    acc = MappingAccuracy()

    # RGB camera for live view
    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", str(WIDTH))
    cam_bp.set_attribute("image_size_y", str(HEIGHT))
    cam = world.spawn_actor(
        cam_bp,
        carla.Transform(carla.Location(x=-6, z=3), carla.Rotation(pitch=-15)),
        attach_to=vehicle
    )

    image_surface = None
    def cam_cb(image):
        nonlocal image_surface
        arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(HEIGHT, WIDTH, 4)
        rgb = arr[:, :, :3][:, :, ::-1]
        image_surface = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
    cam.listen(cam_cb)

    # LiDAR
    lidar_bp = bp_lib.find("sensor.lidar.ray_cast")
    lidar_bp.set_attribute("range", str(MAX_LIDAR_RANGE))
    lidar_bp.set_attribute("channels", "32")
    lidar_bp.set_attribute("points_per_second", "150000")
    lidar_bp.set_attribute("rotation_frequency", "10")
    lidar = world.spawn_actor(lidar_bp, carla.Transform(carla.Location(z=2.5)), attach_to=vehicle)

    # Depth + semantic
    depth_bp = bp_lib.find("sensor.camera.depth")
    sem_bp = bp_lib.find("sensor.camera.semantic_segmentation")
    for bp in (depth_bp, sem_bp):
        bp.set_attribute("image_size_x", str(WIDTH))
        bp.set_attribute("image_size_y", str(HEIGHT))
        bp.set_attribute("fov", str(FOV))
        bp.set_attribute("sensor_tick", "0.0")

    cam_tf = carla.Transform(carla.Location(x=CAM_X, y=CAM_Y, z=CAM_Z), carla.Rotation(pitch=CAM_PITCH))
    depth_cam = world.spawn_actor(depth_bp, cam_tf, attach_to=vehicle)
    sem_cam   = world.spawn_actor(sem_bp, cam_tf, attach_to=vehicle)

    qL, qD, qS = queue.Queue(), queue.Queue(), queue.Queue()
    lidar.listen(qL.put)
    depth_cam.listen(qD.put)
    sem_cam.listen(qS.put)

    print("✅ Fusion collection running (LiDAR + Depth + Semantic), weather-degraded using CURRENT CARLA weather", flush=True)
    print(f"📁 Output folder: {os.path.abspath(SAVE_DIR)}", flush=True)
    print("🛑 Stop anytime with window close (X) or Ctrl+C — mapping accuracy metrics will still print.\n", flush=True)

    saved = 0

    try:
        while saved < NUM_FRAMES:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    raise KeyboardInterrupt

            world.tick()

            # Pull synced triple (hard timeout)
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
                if image_surface is not None:
                    screen.blit(image_surface, (0, 0))
                    pygame.display.flip()
                clock.tick(60)
                continue

            frame = L.frame
            w = world.get_weather()
            rain, fog, wet, clouds, low_light, severity = weather_factors(w)
            rng = np.random.default_rng(seed=(frame * 1009 + 42))

            raw = np.frombuffer(L.raw_data, dtype=np.float32).reshape(-1, 4)
            lidar_pts_deg = degrade_lidar(raw[:, :3], rain, fog, wet, severity, rng, max_range=MAX_LIDAR_RANGE)

            depth_raw = np.frombuffer(D.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4)
            depth_m = decode_depth_meters(depth_raw)
            depth_m_deg = degrade_depth(depth_m, rain, fog, wet, low_light, severity, rng, max_depth_nominal=80.0)
            depth_raw_deg = encode_depth_meters_to_bgra(depth_m_deg)

            sem_raw = np.frombuffer(S.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4)
            sem_id = sem_raw[:, :, 2].astype(np.uint8)
            sem_id_deg = degrade_semantic(sem_id, rain, fog, wet, low_light, severity, rng)
            sem_raw_deg = sem_raw.copy()
            sem_raw_deg[:, :, 2] = sem_id_deg

            tr = vehicle.get_transform()
            loc, rot = tr.location, tr.rotation

            out_path = os.path.join(FRAME_DIR, f"frame_{frame:06d}.npz")
            np.savez_compressed(
                out_path,
                lidar_points=lidar_pts_deg.astype(np.float32),
                depth_bgra=depth_raw_deg.astype(np.uint8),
                sem_bgra=sem_raw_deg.astype(np.uint8),
                location=np.array([loc.x, loc.y, loc.z], dtype=np.float32),
                rotation=np.array([rot.roll, rot.pitch, rot.yaw], dtype=np.float32),
                weather=np.array([rain, fog, wet, clouds, low_light, severity], dtype=np.float32),
            )

            # ---- mapping accuracy updates ----
            acc.add_pose(frame, [loc.x, loc.y, loc.z], [rot.roll, rot.pitch, rot.yaw])

            # ✅ FIXED: compute world points using full sensor transform matrix
            lidar_world_tf = lidar.get_transform()
            pts_world = transform_points_sensor_to_world(lidar_pts_deg, lidar_world_tf)

            use_early = (saved < (NUM_FRAMES // 2))
            acc.add_lidar_geometry_world(lidar_world_tf, pts_world, use_early=use_early)
            # ----------------------------------

            if image_surface is not None:
                screen.blit(image_surface, (0, 0))
                pygame.display.flip()

            saved += 1

            if saved % 100 == 0:
                print(f"  saved {saved}/{NUM_FRAMES} | sev={severity:.2f} rain={rain:.2f} fog={fog:.2f}", flush=True)

            clock.tick(60)

    except KeyboardInterrupt:
        print("\n🛑 Stopping early (KeyboardInterrupt / window close). Writing mapping accuracy...", flush=True)

    finally:
        # Finalize mapping accuracy + print (always)
        try:
            out = acc.finalize()
            os.makedirs(SAVE_DIR, exist_ok=True)
            with open(ACC_METRICS_JSON, "w") as f:
                json.dump(out, f, indent=2)
            print_mapping_accuracy(out, ACC_METRICS_JSON)
        except Exception as ex:
            print(f"\n⚠️ Mapping accuracy finalize/print failed: {ex}", flush=True)

        print("🧹 Cleaning up...", flush=True)
        for s in (lidar, depth_cam, sem_cam, cam):
            try: s.stop()
            except: pass
        for a in (lidar, depth_cam, sem_cam, cam, vehicle):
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
