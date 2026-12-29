#!/usr/bin/env python3
import os
import shutil
import queue
import time
import math
from collections import defaultdict

import carla
import pygame
import numpy as np

###################################
# CONFIG (unchanged)
###################################
SAVE_DIR = "depth_semantic_data"
DEPTH_DIR = os.path.join(SAVE_DIR, "depth")
SEM_DIR = os.path.join(SAVE_DIR, "semantic")
POSE_FILE = os.path.join(SAVE_DIR, "poses.txt")

WIDTH, HEIGHT = 1280, 720
FOV = 90.0
NUM_FRAMES = 2000

CAM_X, CAM_Y, CAM_Z = 1.5, 0.0, 1.7
CAM_PITCH = 0.0

VIS_MIN_D = 1.0
VIS_MAX_D = 80.0

###################################
# IO / helpers (unchanged)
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
    os.makedirs(DEPTH_DIR, exist_ok=True)
    os.makedirs(SEM_DIR, exist_ok=True)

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
# MORE REALISTIC WEATHER MODEL (unchanged)
###################################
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

def degrade_depth_realistic(depth_m, rain, fog, wet, low_light, severity, rng, max_depth_nominal=80.0):
    depth = depth_m.copy()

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
        for _ in range(n_streaks):
            x0 = rng.integers(0, depth.shape[1])
            w  = rng.integers(1, 4)
            y0 = rng.integers(0, depth.shape[0])
            h  = rng.integers(depth.shape[0] // 6, depth.shape[0] // 2)
            y1 = min(depth.shape[0], y0 + h)
            x1 = min(depth.shape[1], x0 + w)
            depth[y0:y1, x0:x1] = 0.0

    return depth

def degrade_semantic_realistic(sem_id, rain, fog, wet, low_light, severity, rng):
    sem = sem_id.copy()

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
# Mapping accuracy metrics (5 metrics; prints at end)
###################################
GRID_RES_M = 1.0  # meters

def _rotmat_from_rpy_deg(roll_deg, pitch_deg, yaw_deg):
    r = math.radians(roll_deg)
    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)

    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)

    Rz = np.array([[cy, -sy, 0.0],
                   [sy,  cy, 0.0],
                   [0.0, 0.0, 1.0]], dtype=np.float32)
    Ry = np.array([[ cp, 0.0, sp],
                   [0.0, 1.0, 0.0],
                   [-sp, 0.0, cp]], dtype=np.float32)
    Rx = np.array([[1.0, 0.0, 0.0],
                   [0.0,  cr, -sr],
                   [0.0,  sr,  cr]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)

def _T_from_pose(loc_xyz, rpy_deg):
    R = _rotmat_from_rpy_deg(rpy_deg[0], rpy_deg[1], rpy_deg[2])
    t = np.array(loc_xyz, dtype=np.float32).reshape(3, 1)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R
    T[:3, 3:4] = t
    return T

def _inv_T(T):
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4, dtype=np.float32)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -(R.T @ t)
    return Ti

def _rot_angle_deg(R):
    tr = float(np.trace(R))
    c = (tr - 1.0) / 2.0
    c = max(-1.0, min(1.0, c))
    return math.degrees(math.acos(c))

def _load_poses_txt(path):
    frames = []
    Ts = []
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 7:
                continue
            fr = int(parts[0])
            x, y, z = map(float, parts[1:4])
            roll, pitch, yaw = map(float, parts[4:7])
            T = _T_from_pose((x, y, z), (roll, pitch, yaw))
            frames.append(fr)
            Ts.append(T)
    return np.array(frames, dtype=np.int32), Ts

def _smooth_poses(Ts, win=21):
    n = len(Ts)
    half = win // 2
    Ts_s = []
    for i in range(n):
        a = max(0, i - half)
        b = min(n, i + half + 1)
        t = np.mean([T[:3, 3] for T in Ts[a:b]], axis=0)
        Rm = np.mean([T[:3, :3] for T in Ts[a:b]], axis=0)
        U, _, Vt = np.linalg.svd(Rm)
        R = (U @ Vt).astype(np.float32)
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = (U @ Vt).astype(np.float32)
        Tn = np.eye(4, dtype=np.float32)
        Tn[:3, :3] = R
        Tn[:3, 3] = t.astype(np.float32)
        Ts_s.append(Tn)
    return Ts_s

def _camera_intrinsics(width, height, fov_deg):
    f = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    fx = fy = float(f)
    cx = float(width) / 2.0
    cy = float(height) / 2.0
    return fx, fy, cx, cy

def _depth_to_world_points(depth_bgra, sem_bgra, T_world_vehicle, stride=8):
    depth_m = decode_depth_meters(depth_bgra)
    sem_id = sem_bgra[:, :, 2].astype(np.uint8)

    keep_ids = {1, 2, 5, 6, 7, 8, 9, 11, 12, 14, 15, 16, 17, 19, 22}
    keep = np.isin(sem_id, list(keep_ids))

    valid = (depth_m > 0.5) & (depth_m < VIS_MAX_D) & keep
    valid = valid[::stride, ::stride]
    if not np.any(valid):
        return None

    depth_ds = depth_m[::stride, ::stride]
    ys, xs = np.nonzero(valid)
    z = depth_ds[ys, xs].astype(np.float32)

    fx, fy, cx, cy = _camera_intrinsics(WIDTH, HEIGHT, FOV)
    u = (xs * stride).astype(np.float32)
    v = (ys * stride).astype(np.float32)

    x_img = (u - cx) * z / fx
    y_img = (v - cy) * z / fy
    z_img = z

    # Approx sensor coords
    X = z_img
    Y = x_img
    Z = -y_img
    pts_sensor = np.stack([X, Y, Z], axis=1).astype(np.float32)

    # camera mount on vehicle
    R_cam = _rotmat_from_rpy_deg(0.0, CAM_PITCH, 0.0)
    t_cam = np.array([CAM_X, CAM_Y, CAM_Z], dtype=np.float32)
    pts_vehicle = (pts_sensor @ R_cam.T) + t_cam

    # vehicle -> world
    Rv = T_world_vehicle[:3, :3]
    tv = T_world_vehicle[:3, 3]
    pts_world = (pts_vehicle @ Rv.T) + tv
    return pts_world.astype(np.float32)

def _world_to_grid_xy(x, y, res=GRID_RES_M):
    return int(np.floor(x / res)), int(np.floor(y / res))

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

def compute_mapping_accuracy_metrics(save_dir):
    pose_path = os.path.join(save_dir, "poses.txt")
    if not os.path.exists(pose_path):
        raise FileNotFoundError(f"Missing pose file: {pose_path}")

    frames, Ts = _load_poses_txt(pose_path)
    if len(Ts) < 30:
        raise RuntimeError("Not enough poses to compute metrics (need >= 30).")

    # 1) RPE proxy: raw vs smoothed
    Ts_ref = _smooth_poses(Ts, win=21)
    delta = 10

    rpe_t = []
    rpe_r = []
    for i in range(0, len(Ts) - delta):
        Ti, Tj = Ts[i], Ts[i + delta]
        Ri, Rj = Ts_ref[i], Ts_ref[i + delta]

        d_est = _inv_T(Ti) @ Tj
        d_ref = _inv_T(Ri) @ Rj
        E = _inv_T(d_ref) @ d_est

        rpe_t.append(float(np.linalg.norm(E[:3, 3])))
        rpe_r.append(_rot_angle_deg(E[:3, :3]))

    RPE_trans_m = float(np.mean(rpe_t)) if rpe_t else None
    RPE_rot_deg = float(np.mean(rpe_r)) if rpe_r else None

    # 2) Coverage / 3) Density / 4) Jaccard
    free_cells = set()
    occupied_cells = set()
    occ_counts = defaultdict(int)

    stride = 8
    half = len(frames) // 2
    vox_A = set()
    vox_B = set()
    voxel = 1.0

    for idx, fr in enumerate(frames):
        depth_path = os.path.join(save_dir, "depth", f"depth_{fr:06d}.npy")
        sem_path   = os.path.join(save_dir, "semantic", f"sem_{fr:06d}.npy")
        if not (os.path.exists(depth_path) and os.path.exists(sem_path)):
            continue

        depth_bgra = np.load(depth_path)
        sem_bgra = np.load(sem_path)

        pts_w = _depth_to_world_points(depth_bgra, sem_bgra, Ts[idx], stride=stride)
        if pts_w is None or pts_w.shape[0] == 0:
            continue

        # ray origin: vehicle position
        ox = float(Ts[idx][:3, 3][0])
        oy = float(Ts[idx][:3, 3][1])
        gx0, gy0 = _world_to_grid_xy(ox, oy, GRID_RES_M)

        for p in pts_w:
            gx1, gy1 = _world_to_grid_xy(float(p[0]), float(p[1]), GRID_RES_M)
            ray = _bresenham_2d(gx0, gy0, gx1, gy1)
            for c in ray[:-1]:
                free_cells.add(c)
            if ray:
                occupied_cells.add(ray[-1])
                occ_counts[ray[-1]] += 1

        vx = np.floor(pts_w[:, 0] / voxel).astype(np.int32)
        vy = np.floor(pts_w[:, 1] / voxel).astype(np.int32)
        vz = np.floor(pts_w[:, 2] / voxel).astype(np.int32)
        vox = set(zip(vx.tolist(), vy.tolist(), vz.tolist()))
        if idx < half:
            vox_A |= vox
        else:
            vox_B |= vox

    explored = free_cells | occupied_cells

    if explored:
        xs = [c[0] for c in explored]
        ys = [c[1] for c in explored]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        total_cells = max(1, (max_x - min_x + 1) * (max_y - min_y + 1))
        Coverage_pct = 100.0 * len(explored) / float(total_cells)
    else:
        Coverage_pct = 0.0

    if len(occ_counts) > 0:
        counts = np.array(list(occ_counts.values()), dtype=np.float32)
        mu = float(np.mean(counts))
        sigma = float(np.std(counts))
        Density_CV = (sigma / mu) if mu > 1e-9 else None
    else:
        Density_CV = None

    union = len(vox_A | vox_B)
    inter = len(vox_A & vox_B)
    Jaccard_overlap = (float(inter) / float(union)) if union > 0 else None

    return {
        "RPE_trans_m": RPE_trans_m,
        "RPE_rot_deg": RPE_rot_deg,
        "Coverage_pct": float(Coverage_pct),
        "Density_CV": Density_CV,
        "Jaccard_overlap": Jaccard_overlap,
        "meta": {
            "rpe_delta_frames": delta,
            "depth_stride": stride,
            "grid_cell_m": GRID_RES_M,
            "voxel_m": voxel,
            "explored_cells": int(len(explored)),
            "occupied_cells": int(len(occupied_cells)),
            "free_cells": int(len(free_cells)),
        }
    }

def print_mapping_accuracy(metrics_dict, save_dir):
    def fmt(x, nd=6):
        if x is None:
            return "None"
        try:
            return f"{float(x):.{nd}f}"
        except Exception:
            return str(x)

    print("\n==================== FINAL MAPPING ACCURACY (DEPTH+SEM) ====================", flush=True)
    print(f"📁 Output folder: {os.path.abspath(save_dir)}", flush=True)
    print(f"RPE_trans_m ↓      = {fmt(metrics_dict.get('RPE_trans_m'))} m", flush=True)
    print(f"RPE_rot_deg ↓      = {fmt(metrics_dict.get('RPE_rot_deg'))} deg", flush=True)
    print(f"Coverage_% ↑       = {fmt(metrics_dict.get('Coverage_pct'))} %", flush=True)
    print(f"Density_CV ↓       = {fmt(metrics_dict.get('Density_CV'))} (unitless)", flush=True)
    print(f"Jaccard_overlap ↑  = {fmt(metrics_dict.get('Jaccard_overlap'))} (0–1)", flush=True)
    print("=============================================================================\n", flush=True)

###################################
# MAIN (process unchanged; metrics print reliably at end)
###################################
def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH * 2, HEIGHT))
    pygame.display.set_caption("Semantic (left) | Depth (right) — REALISTIC WEATHER DEGRADED")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 18)

    client = carla.Client("localhost", 2000)
    client.set_timeout(15.0)
    world = client.get_world()
    bp_lib = world.get_blueprint_library()

    reset_environment(world)

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    vehicle = world.spawn_actor(
        bp_lib.filter("vehicle.tesla.model3")[0],
        world.get_map().get_spawn_points()[0]
    )

    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(42)

    vehicle.set_autopilot(True, tm.get_port())
    tm.ignore_lights_percentage(vehicle, 100)
    tm.ignore_signs_percentage(vehicle, 100)
    tm.ignore_vehicles_percentage(vehicle, 100)
    tm.auto_lane_change(vehicle, False)
    tm.vehicle_percentage_speed_difference(vehicle, -30)

    depth_bp = bp_lib.find("sensor.camera.depth")
    sem_bp = bp_lib.find("sensor.camera.semantic_segmentation")

    for bp in (depth_bp, sem_bp):
        bp.set_attribute("image_size_x", str(WIDTH))
        bp.set_attribute("image_size_y", str(HEIGHT))
        bp.set_attribute("fov", str(FOV))
        bp.set_attribute("sensor_tick", "0.0")

    cam_tf = carla.Transform(
        carla.Location(x=CAM_X, y=CAM_Y, z=CAM_Z),
        carla.Rotation(pitch=CAM_PITCH)
    )

    depth_cam = world.spawn_actor(depth_bp, cam_tf, attach_to=vehicle)
    sem_cam = world.spawn_actor(sem_bp, cam_tf, attach_to=vehicle)

    qD, qS = queue.Queue(), queue.Queue()
    depth_cam.listen(qD.put)
    sem_cam.listen(qS.put)

    saved = 0
    last_sem_surface = None
    last_depth_surface = None

    print("🧠 Collecting depth+semantic (REALISTIC weather degradation; uses current CARLA weather)", flush=True)
    print(f"📁 Output folder: {os.path.abspath(SAVE_DIR)}", flush=True)
    print("🛑 Stop anytime with window close (X) or Ctrl+C — accuracy metrics will still print.\n", flush=True)

    fpose = None
    try:
        fpose = open(POSE_FILE, "w")

        while saved < NUM_FRAMES:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    raise KeyboardInterrupt

            world.tick()

            dimg, simg = None, None
            start = time.time()
            while time.time() - start < 1.0:
                try:
                    if dimg is None:
                        dimg = qD.get(timeout=0.05)
                    if simg is None:
                        simg = qS.get(timeout=0.05)
                except queue.Empty:
                    continue

                if dimg.frame == simg.frame:
                    break
                elif dimg.frame < simg.frame:
                    dimg = None
                else:
                    simg = None

            if dimg is None or simg is None or dimg.frame != simg.frame:
                if last_sem_surface is not None and last_depth_surface is not None:
                    screen.blit(last_sem_surface, (0, 0))
                    screen.blit(last_depth_surface, (WIDTH, 0))
                    pygame.display.flip()
                clock.tick(60)
                continue

            frame = dimg.frame

            depth_raw = np.frombuffer(dimg.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4)
            sem_raw = np.frombuffer(simg.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4)

            w = world.get_weather()
            rain, fog, wet, clouds, low_light, severity = weather_factors(w)

            rng = np.random.default_rng(seed=(frame * 1009 + 42))

            depth_m = decode_depth_meters(depth_raw)
            depth_m_deg = degrade_depth_realistic(
                depth_m, rain, fog, wet, low_light, severity, rng, max_depth_nominal=80.0
            )
            depth_raw_deg = encode_depth_meters_to_bgra(depth_m_deg)

            sem_id = sem_raw[:, :, 2].astype(np.uint8)
            sem_id_deg = degrade_semantic_realistic(sem_id, rain, fog, wet, low_light, severity, rng)
            sem_raw_deg = sem_raw.copy()
            sem_raw_deg[:, :, 2] = sem_id_deg

            depth_path = os.path.join(DEPTH_DIR, f"depth_{frame:06d}.npy")
            sem_path   = os.path.join(SEM_DIR,   f"sem_{frame:06d}.npy")
            np.save(depth_path, depth_raw_deg)
            np.save(sem_path, sem_raw_deg)

            tr = vehicle.get_transform()
            loc, rot = tr.location, tr.rotation
            fpose.write(
                f"{frame} {loc.x:.6f} {loc.y:.6f} {loc.z:.6f} "
                f"{rot.roll:.6f} {rot.pitch:.6f} {rot.yaw:.6f}\n"
            )

            sem_rgb = PALETTE[sem_id_deg]
            dm = np.clip(depth_m_deg, VIS_MIN_D, VIS_MAX_D)
            dn = ((dm - VIS_MIN_D) / (VIS_MAX_D - VIS_MIN_D) * 255).astype(np.uint8)
            depth_rgb = np.stack([dn] * 3, axis=2)

            last_sem_surface = surface_from_rgb(sem_rgb)
            last_depth_surface = surface_from_rgb(depth_rgb)

            screen.blit(last_sem_surface, (0, 0))
            screen.blit(last_depth_surface, (WIDTH, 0))

            txt = f"rain={rain:.2f} fog={fog:.2f} wet={wet:.2f} lowLight={low_light:.2f} sev={severity:.2f}"
            overlay = font.render(txt, True, (255, 255, 255))
            screen.blit(overlay, (10, 10))

            pygame.display.flip()

            saved += 1
            if saved % 100 == 0:
                print(f"  saved {saved}/{NUM_FRAMES} | sev={severity:.2f}", flush=True)

            clock.tick(60)

    except KeyboardInterrupt:
        print("\n🛑 Stopping early (KeyboardInterrupt / window close).", flush=True)

    finally:

        # 1) close pose file FIRST so metrics can read complete data
        try:
            if fpose is not None:
                fpose.flush()
                fpose.close()
        except Exception:
            pass

        # 2) compute + PRINT metrics BEFORE cleanup
        try:
            metrics = compute_mapping_accuracy_metrics(SAVE_DIR)
            print_mapping_accuracy(metrics, SAVE_DIR)
        except Exception as ex:
            print(f"\n⚠️ Mapping accuracy metrics failed: {ex}", flush=True)

        # 3) cleanup (unchanged)
        try: depth_cam.stop()
        except: pass
        try: sem_cam.stop()
        except: pass
        for a in (depth_cam, sem_cam, vehicle):
            try:
                a.destroy()
            except Exception:
                pass

        settings = world.get_settings()
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)

        pygame.quit()
        print(f"✅ Done. Saved {saved} frames.", flush=True)

if __name__ == "__main__":
    main()
