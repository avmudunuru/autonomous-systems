#!/usr/bin/env python3
import carla
import pygame
import numpy as np
import os
import shutil
import time
import json
import threading
from collections import defaultdict

###################################
# METRICS LOGGER (shared)
###################################
class RunMetrics:
    P_WATTS_DEFAULT = {"lidar": 10.0, "rgb": 2.0, "depth": 4.0, "sem": 3.0}

    CPU_WATTS_EQUIV = 15.0
    ENERGY_NORM_W   = 30.0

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

        # ✅ Return results so the main() can ALWAYS print them at the end
        return out, metrics_path

    @staticmethod
    def print_4_metrics_only(out, metrics_path):
        # Print exactly the 4 requested metric outputs (plus compute sub-metrics you specified)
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

    # Metrics
    active = {"lidar": True, "rgb": True, "depth": False, "sem": False}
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

        metrics.add_file_bytes(out_path)
        metrics.frames_saved += 1
        metrics.frame_end()

    lidar.listen(lidar_callback)

    print("🌧️ Weather-degraded LiDAR running (surroundings degrade realistically)", flush=True)
    print(f"📁 Output folder: {os.path.abspath(SAVE_DIR)}", flush=True)
    print("🧾 Metrics will be written to: run_metrics.json (inside the output folder)", flush=True)
    print("🛑 Stop anytime with window close (X) or Ctrl+C — metrics will still print.\n", flush=True)

    tick_count = 0
    try:
        for _ in range(NUM_FRAMES):
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    raise KeyboardInterrupt

            world.tick()
            metrics.tick(active)

            tick_count += 1
            if tick_count % 200 == 0:
                print(f"[progress] ticks={tick_count} frames_saved={metrics.frames_saved}/{NUM_FRAMES}", flush=True)

            clock.tick(60)
            if image_surface is not None:
                display.blit(image_surface, (0, 0))
                pygame.display.flip()

    except KeyboardInterrupt:
        print("\n🛑 Stopping early (KeyboardInterrupt / window close). Writing metrics...", flush=True)

    finally:
        # IMPORTANT: finalize() FIRST, then cleanup.
        # This guarantees the metrics are computed and printed even if cleanup throws.
        out = None
        metrics_path = None
        try:
            out, metrics_path = metrics.finalize(extra={"run_type": "lidar_only", "num_frames_target": NUM_FRAMES})
            RunMetrics.print_4_metrics_only(out, metrics_path)  # ✅ ALWAYS prints the 4 requested values
        except Exception as ex:
            print(f"\n⚠️ Metrics finalize/print failed: {ex}", flush=True)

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
