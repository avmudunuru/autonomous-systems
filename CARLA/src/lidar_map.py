import numpy as np
import open3d as o3d
import glob
import math

def transform(points, location, yaw):
    yaw = math.radians(yaw)
    R = np.array([
        [math.cos(yaw), -math.sin(yaw), 0],
        [math.sin(yaw),  math.cos(yaw), 0],
        [0, 0, 1]
    ])
    return (R @ points.T).T + np.array(location)

all_points = []

files = sorted(glob.glob("lidar_frames/*.npz"))
print(f"Processing {len(files)} frames...")

for f in files:
    data = np.load(f)
    pts = data["points"]
    loc = data["location"]
    yaw = data["rotation"][2]

    # ✅ NEW: remove near-field speckle/backscatter (real LiDAR pipelines do this)
    r = np.linalg.norm(pts, axis=1)
    pts = pts[(r > 2.0) & (r < 120.0)]

    world_pts = transform(pts, loc, yaw)
    all_points.append(world_pts)

points = np.vstack(all_points)

# Remove ground (your original)
points = points[points[:, 2] > -1.3]

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)

# Downsample (your original)
pcd = pcd.voxel_down_sample(0.3)

# ✅ NEW: outlier removal (helps rain/fog artifacts without removing the city)
pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

o3d.visualization.draw_geometries([pcd])
o3d.io.write_point_cloud("city_map.ply", pcd)

print("City map saved as city_map.ply")
