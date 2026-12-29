#!/usr/bin/env python3
import os
import shutil
import queue
import time
import json
import threading
from collections import defaultdict

import carla
import pygame
import numpy as np

###################################
# METRICS LOGGER (shared)
###################################
class RunMetrics:
    # ✅ Added "sem": 3.0 (reasonable fixed default)
    P_WATTS_DEFAULT = {"lidar": 10.0, "rgb": 2.0, "depth": 4.0, "sem": 3.0}

    # --- Added for required outputs (does not change run behavior) ---
    CPU_WATTS_EQUIV = 15.0
    ENERGY_NORM_W   = 30.0
    # ---------------------------------------------------------------

    def __init__(self, save_dir, power_watts=None):
        self.save_dir = save_dir
        self.power = dict(self.P_WATTS_DEFAULT if power_watts is None else power_watts)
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
            for k, v in active_dict.items():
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

        sensor_energy_j = 0.0
        for s, P in self.power.items():
            sensor_energy_j += float(P) * float(on_time.get(s, 0.0))

        total_bytes = int(bytes_written.get("total", 0))
        bandwidth_Bps = (total_bytes / wall) if wall > 0 else None
        cpu_time_per_frame_s = (cpu / frames_saved) if frames_saved > 0 else None

        cpu_energy_eq_j = float(self.CPU_WATTS_EQUIV) * float(cpu)

        denom = float(self.ENERGY_NORM_W) * float(wall) if wall > 0 else None
        D1 = ((sensor_energy_j + cpu_energy_eq_j) / denom) if denom else None

        out = {
            "frames_saved": frames_saved,
            "wall_time_s": wall,
            "cpu_time_s": cpu,
            "cpu_time_per_frame_s": cpu_time_per_frame_s,
            "on_time_s": on_time,
            "bytes_written": bytes_written,
            "bandwidth_Bps": bandwidth_Bps,
            "sensor_power_watts": dict(self.power),
            "sensor_energy_j": sensor_energy_j,
            "cpu_watts_equiv": float(self.CPU_WATTS_EQUIV),
            "cpu_energy_equiv_j": cpu_energy_eq_j,
            "energy_norm_w": float(self.ENERGY_NORM_W),
            "D1_energy_cost_score": D1,
            "avg_proc_time_s": float(np.mean(proc_times)) if proc_times else None,
            "p95_proc_time_s": float(np.percentile(proc_times, 95)) if proc_times else None,
        }
        if extra:
            out.update(extra)

        os.makedirs(self.save_dir, exist_ok=True)
        metrics_path = os.path.join(self.save_dir, filename)
        with open(metrics_path, "w") as f:
            json.dump(out, f, indent=2)

        # ✅ Return results so main() can ALWAYS print the 4 metrics at the end
        return out, metrics_path

    @staticmethod
    def print_4_metrics_only(out, metrics_path):
        # Prints exactly the 4 requested metric outputs (plus compute sub-metrics you specified)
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
# MORE REALISTIC WEATHER MODEL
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

    # Metrics
    active = {"lidar": False, "rgb": False, "depth": True, "sem": True}
    metrics = RunMetrics(SAVE_DIR)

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
    print("🧾 Metrics will be written to: run_metrics.json (inside the output folder)", flush=True)
    print("🛑 Stop anytime with window close (X) or Ctrl+C — metrics will still print.\n", flush=True)

    try:
        with open(POSE_FILE, "w") as fpose:
            while saved < NUM_FRAMES:
                for e in pygame.event.get():
                    if e.type == pygame.QUIT:
                        raise KeyboardInterrupt

                world.tick()
                metrics.tick(active)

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
                    if last_sem_surface and last_depth_surface:
                        screen.blit(last_sem_surface, (0, 0))
                        screen.blit(last_depth_surface, (WIDTH, 0))
                        pygame.display.flip()
                    clock.tick(60)
                    continue

                metrics.frame_start()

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

                metrics.add_file_bytes(depth_path)
                metrics.add_file_bytes(sem_path)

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
                metrics.frames_saved = saved
                metrics.frame_end()

                if saved % 100 == 0:
                    print(f"  saved {saved}/{NUM_FRAMES} | sev={severity:.2f}", flush=True)

                clock.tick(60)

    except KeyboardInterrupt:
        print("\n🛑 Stopping early (KeyboardInterrupt / window close). Writing metrics...", flush=True)

    finally:
        # ✅ Print metrics FIRST (reliably), then cleanup.
        out = None
        metrics_path = None
        try:
            metrics.add_file_bytes(POSE_FILE)
            out, metrics_path = metrics.finalize(extra={"run_type": "depth_semantic", "num_frames_target": NUM_FRAMES})
            RunMetrics.print_4_metrics_only(out, metrics_path)
        except Exception as ex:
            print(f"\n⚠️ Metrics finalize/print failed: {ex}", flush=True)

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
