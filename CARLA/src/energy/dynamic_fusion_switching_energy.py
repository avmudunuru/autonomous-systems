# =========================
# Fusion dynamic switch code (prints 4 metrics to terminal at end; otherwise unchanged)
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
# METRICS LOGGER (shared)
###################################
class RunMetrics:
    """
    Energy/compute proxy logger:
      - on_time_s: seconds each sensor is "active"
      - bytes_written: total bytes written to disk
      - cpu_time_s: CPU time used by this process
      - proc_times: wall processing time per saved frame
    """

    P_WATTS_DEFAULT = {
        "lidar": 10.0,
        "rgb": 2.0,
        "depth": 4.0,
        # semantic is compute, not a physical sensor -> accounted by cpu/proc time
    }

    # Defaults (match the other codes' assumptions)
    CPU_WATTS_EQUIV_DEFAULT = 15.0   # W, CPU power proxy while your Python process is active
    ENERGY_NORM_W_DEFAULT   = 20.0   # W, normalization baseline for D1 (keeps score ~O(1))

    def __init__(self, save_dir, power_watts=None,
                 cpu_watts_equiv=None, energy_norm_w=None):
        self.save_dir = save_dir
        self.power = dict(self.P_WATTS_DEFAULT if power_watts is None else power_watts)

        self.cpu_watts_equiv = float(self.CPU_WATTS_EQUIV_DEFAULT if cpu_watts_equiv is None else cpu_watts_equiv)
        self.energy_norm_w   = float(self.ENERGY_NORM_W_DEFAULT   if energy_norm_w   is None else energy_norm_w)

        self.on_time_s = defaultdict(float)
        self.bytes_written = defaultdict(int)
        self.proc_times = []
        self.frames_saved = 0

        self._start_wall = time.time()
        self._start_cpu = time.process_time()
        self._last_tick = self._start_wall

        self._frame_t0 = None
        self._lock = threading.Lock()

    def tick(self, active_dict):
        now = time.time()
        dt = now - self._last_tick
        self._last_tick = now
        with self._lock:
            for k, v in active_dict.items():  # ✅ fixed
                if v:
                    self.on_time_s[k] += dt

    def frame_start(self):
        self._frame_t0 = time.perf_counter()

    def frame_end(self):
        if self._frame_t0 is not None:
            dt = time.perf_counter() - self._frame_t0
            with self._lock:
                self.proc_times.append(dt)
            self._frame_t0 = None

    def add_file_bytes(self, path, label="total"):
        try:
            sz = os.path.getsize(path)
        except Exception:
            return
        with self._lock:
            self.bytes_written[label] += sz
            self.bytes_written["total"] += sz

    def finalize(self, extra=None, filename="run_metrics.json"):
        wall = time.time() - self._start_wall
        cpu = time.process_time() - self._start_cpu

        with self._lock:
            on_time = dict(self.on_time_s)
            bytes_written = dict(self.bytes_written)
            proc_times = list(self.proc_times)
            frames_saved = int(self.frames_saved)

        # (1) Sensor energy proxy (J)
        sensor_energy_j = 0.0
        for s, P in self.power.items():
            sensor_energy_j += float(P) * float(on_time.get(s, 0.0))

        # (2) Bandwidth proxy (B/s)
        total_bytes = int(bytes_written.get("total", 0))
        bandwidth_Bps = (float(total_bytes) / float(wall)) if wall > 0 else None

        # (3) Compute load proxies
        cpu_time_per_frame_s = (float(cpu) / float(frames_saved)) if frames_saved > 0 else None
        avg_proc_time_s = float(np.mean(proc_times)) if proc_times else None
        p95_proc_time_s = float(np.percentile(proc_times, 95)) if proc_times else None

        # (4) D1 combined dimensionless score
        cpu_energy_j_proxy = float(self.cpu_watts_equiv) * float(cpu)
        denom = float(self.energy_norm_w) * float(wall) if wall > 0 else None
        D1_energy_cost_score = ((sensor_energy_j + cpu_energy_j_proxy) / denom) if denom else None

        out = {
            "frames_saved": frames_saved,
            "wall_time_s": wall,
            "cpu_time_s": cpu,

            "on_time_s": on_time,

            "bytes_written": bytes_written,
            "bandwidth_Bps": bandwidth_Bps,

            "cpu_time_per_frame_s": cpu_time_per_frame_s,
            "avg_proc_time_s": avg_proc_time_s,
            "p95_proc_time_s": p95_proc_time_s,

            "sensor_power_watts": dict(self.power),
            "sensor_energy_j": sensor_energy_j,

            "cpu_watts_equiv": float(self.cpu_watts_equiv),
            "energy_norm_w": float(self.energy_norm_w),
            "cpu_energy_j_proxy": cpu_energy_j_proxy,
            "D1_energy_cost_score": D1_energy_cost_score,
        }
        if extra:
            out.update(extra)

        os.makedirs(self.save_dir, exist_ok=True)
        metrics_path = os.path.join(self.save_dir, filename)
        with open(metrics_path, "w") as f:
            json.dump(out, f, indent=2)

        return out, metrics_path

    @staticmethod
    def print_4_metrics_only(out, metrics_path):
        def fmt(x, nd=6):
            if x is None:
                return "None"
            if isinstance(x, (int, np.integer)):
                return str(int(x))
            try:
                return f"{float(x):.{nd}f}"
            except Exception:
                return str(x)

        print("\n==================== FINAL 4 METRICS ====================", flush=True)
        print(f"Saved metrics JSON -> {metrics_path}", flush=True)

        # 1) Sensor on-time
        print("\n1) Sensor on-time (on_time_s):", flush=True)
        on_time = out.get("on_time_s", {})
        for k in sorted(on_time.keys()):
            print(f"   {k}: {fmt(on_time[k])} s", flush=True)

        # 2) Bandwidth
        print("\n2) Sensor data rate / bandwidth (bandwidth_Bps):", flush=True)
        print(f"   bandwidth_Bps: {fmt(out.get('bandwidth_Bps'))} B/s", flush=True)

        # 3) Compute load proxy
        print("\n3) Compute load proxy:", flush=True)
        print(f"   cpu_time_s:            {fmt(out.get('cpu_time_s'))} s", flush=True)
        print(f"   cpu_time_per_frame_s:  {fmt(out.get('cpu_time_per_frame_s'))} s/frame", flush=True)
        print(f"   avg_proc_time_s:       {fmt(out.get('avg_proc_time_s'))} s/frame (wall)", flush=True)
        print(f"   p95_proc_time_s:       {fmt(out.get('p95_proc_time_s'))} s/frame (wall)", flush=True)

        # 4) D1 combined score
        print("\n4) D1 combined score (D1_energy_cost_score):", flush=True)
        print(f"   D1_energy_cost_score:  {fmt(out.get('D1_energy_cost_score'))} (dimensionless)", flush=True)
        print("==========================================================\n", flush=True)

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

    # Metrics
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
                metrics.add_file_bytes(out_path)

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
                metrics.add_file_bytes(out_path)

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
        print("\n🛑 Stopping early (KeyboardInterrupt / window close). Writing metrics...", flush=True)

    finally:
        # ✅ Print metrics FIRST, then cleanup.
        out = None
        metrics_path = None
        try:
            out, metrics_path = metrics.finalize(extra={"run_type": "fusion_dynamic_switch", "num_frames_target": NUM_FRAMES})
            RunMetrics.print_4_metrics_only(out, metrics_path)
        except Exception as ex:
            print(f"\n⚠️ Metrics finalize/print failed: {ex}", flush=True)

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
