"""A new, small test of the recovered math using synthetic observations.

Run with Python and NumPy. No CARLA server, downloaded scans or GUI needed.
"""
from types import SimpleNamespace

import numpy as np
from excerpts import (
    classify_weather, decode_depth_meters, rot_from_rpy, select_mode, transform,
    transform_points_sensor_to_world,
)


class ExamplePose:
    def __init__(self, x, y=0, yaw=0):
        self.matrix = np.eye(4)
        self.matrix[:3, :3] = rot_from_rpy(0, 0, np.deg2rad(yaw))
        self.matrix[:3, 3] = [x, y, 0]

    def get_matrix(self):
        return self.matrix


def check_alignment():
    # The same streetlight appears ahead, then behind, then to the left
    # of a sensor that has turned 90 degrees. Each reading is in metres.
    observations = [
        (ExamplePose(0), [10, 2, 3]),
        (ExamplePose(20), [-10, 2, 3]),
        (ExamplePose(10, -8, 90), [10, 0, 3]),
    ]
    world_points = []
    for pose, point in observations:
        world = transform_points_sensor_to_world(np.array([point]), pose)[0]
        print(f"Local {point!s:>12}  ->  world {world.round(4).tolist()}")
        world_points.append(world)
    np.testing.assert_allclose(world_points, [[10, 2, 3]] * 3, atol=1e-6)
    np.testing.assert_allclose(transform(np.array([[10, 0, 3]]), [10, -8, 0], 90),
                               [[10, 2, 3]], atol=1e-6)
    empty = transform_points_sensor_to_world(np.empty((0, 3)), ExamplePose(0))
    np.testing.assert_equal(empty.shape, (0, 3))
    print("All three observations align. Stacking the first two raw scans "
          "would put the streetlight 20 metres apart.")


def check_sensors():
    for rain, cloud, fog, label, mode in [
        (0, 0, 0, "SUNNY", "FUSION"),
        (4.9, 19.9, 19.9, "SUNNY", "FUSION"),
        (0, 20, 0, "CLOUDY", "LIDAR_ONLY"),
        (0, 0, 20, "CLOUDY", "LIDAR_ONLY"),
        (5, 40, 0, "RAINY_OR_WET", "LIDAR_ONLY"),
    ]:
        w = SimpleNamespace(precipitation=rain, cloudiness=cloud, fog_density=fog)
        np.testing.assert_equal(classify_weather(w), label)
        np.testing.assert_equal(select_mode(w), mode)
        print(f"Rain {rain:4g}, cloud {cloud:4g}, fog {fog:4g}  ->  {mode}")
    pixels = np.array([[[0, 0, 0, 255], [128, 0, 0, 255], [255, 255, 255, 0]]],
                      dtype=np.uint8)
    np.testing.assert_allclose(decode_depth_meters(pixels), [[0, 500, 1000]], atol=1e-4)
    print("Depth decoding and weather boundary checks passed.")


if __name__ == "__main__":
    check_alignment()
    check_sensors()
