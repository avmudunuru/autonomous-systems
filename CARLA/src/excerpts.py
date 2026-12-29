"""Selected January 2026 CARLA code, assembled for review.

These are transcriptions of short functions from the research chats. Formatting,
imports and deferred annotations are for this standalone module. The last two
wrappers are adaptations of call-site lines. See the project README for scope.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import carla


# Weather-aware collector. These thresholds use the simulator's weather fields.
def classify_weather(w: carla.WeatherParameters):
    rain = float(w.precipitation)
    cloud = float(w.cloudiness)
    fog = float(w.fog_density)
    if rain >= 5.0:
        return "RAINY_OR_WET"
    if cloud >= 20.0 or fog >= 20.0:
        return "CLOUDY"
    return "SUNNY"


# Depth and semantic map builder. The simulator stores the range in three bytes.
def decode_depth_meters(raw_bgra):
    r = raw_bgra[:, :, 2].astype(np.float32)
    g = raw_bgra[:, :, 1].astype(np.float32)
    b = raw_bgra[:, :, 0].astype(np.float32)
    depth_norm = (r + g * 256.0 + b * 256.0 * 256.0) / (256.0**3 - 1.0)
    return depth_norm * 1000.0


# LiDAR-only map builder. This particular offline path uses yaw in degrees.
def transform(points, location, yaw):
    yaw = math.radians(yaw)
    R = np.array([
        [math.cos(yaw), -math.sin(yaw), 0],
        [math.sin(yaw),  math.cos(yaw), 0],
        [0, 0, 1]
    ])
    return (R @ points.T).T + np.array(location)


# Dynamic map builder. The inputs to this helper are radians.
def rot_from_rpy(roll, pitch, yaw):
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy_, sy_ = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float32)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float32)
    Rz = np.array([[cy_, -sy_, 0], [sy_, cy_, 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


# New wrapper around the collector's selection lines.
def select_mode(w):
    cue = classify_weather(w)
    mode = "FUSION" if cue == "SUNNY" else "LIDAR_ONLY"
    return mode


# Adapted from the fusion metrics helper. Input normalization and shape checks
# were added for this example. Use the sensor pose corresponding to the scan.
def transform_points_sensor_to_world(points_sensor_xyz, sensor_transform: carla.Transform):
    if points_sensor_xyz is None or points_sensor_xyz.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    pts = np.asarray(points_sensor_xyz, dtype=np.float64)
    Tws = np.array(sensor_transform.get_matrix(), dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or Tws.shape != (4, 4):
        raise ValueError("Expected N x 3 points and a 4 x 4 sensor-to-world matrix")
    ones = np.ones((len(pts), 1), dtype=np.float64)
    pts_h = np.hstack([pts, ones])
    pts_w_h = (Tws @ pts_h.T).T
    return pts_w_h[:, :3]
