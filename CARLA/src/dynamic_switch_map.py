#!/usr/bin/env python3
import os
import glob
import numpy as np
import open3d as o3d

###################################
# CONFIG
###################################
DATA_DIR = "dynamic_switch_run"
FRAME_DIR = os.path.join(DATA_DIR, "frames")
OUT = "dynamic_switch_fused_map.ply"

WIDTH, HEIGHT = 1280, 720
FOV = 90.0

CAM_X, CAM_Y, CAM_Z = 1.5, 0.0, 1.7
CAM_PITCH = 0.0

MIN_DEPTH = 1.5
MAX_DEPTH = 80.0

# ✅ Use ALL frames
FRAME_STRIDE = 1

# speed/quality knobs (keep as-is, still maps fully)
PIXEL_STRIDE = 2
EARLY_VOXEL = 0.20
FINAL_VOXEL = 0.22

# rain speckle cleanup for LiDAR
LIDAR_MIN_RANGE = 2.0

###################################
fx = fy = WIDTH / (2.0 * np.tan(np.deg2rad(FOV / 2.0)))
cx, cy = WIDTH / 2.0, HEIGHT / 2.0

def rot_from_rpy(roll, pitch, yaw):
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy_, sy_ = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]], dtype=np.float32)
    Ry = np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]], dtype=np.float32)
    Rz = np.array([[cy_,-sy_,0],[sy_,cy_,0],[0,0,1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)

def decode_depth_meters(raw_bgra):
    r = raw_bgra[:, :, 2].astype(np.float32)
    g = raw_bgra[:, :, 1].astype(np.float32)
    b = raw_bgra[:, :, 0].astype(np.float32)
    depth_norm = (r + g*256.0 + b*256.0*256.0) / (256.0**3 - 1.0)
    return depth_norm * 1000.0

def main():
    files = sorted(glob.glob(os.path.join(FRAME_DIR, "frame_*.npz")))[::FRAME_STRIDE]
    print(f"Processing {len(files)} frames (ALL frames used)...")

    STATIC_CLASSES = {1,2,5,6,7,8,9,11,12,14,15,16,17,18,19,22}

    Rc = rot_from_rpy(0.0, np.deg2rad(CAM_PITCH), 0.0)
    Tc = np.array([CAM_X, CAM_Y, CAM_Z], dtype=np.float32)

    all_pts = []

    for i, fp in enumerate(files):
        data = np.load(fp)

        lidar_pts = data["lidar_points"].astype(np.float32)
        T = data["location"].astype(np.float32)
        rpy_deg = data["rotation"].astype(np.float32)
        rpy = np.deg2rad(rpy_deg)
        Rw = rot_from_rpy(rpy[0], rpy[1], rpy[2])

        # LiDAR -> world
        if lidar_pts.size > 0:
            r = np.linalg.norm(lidar_pts, axis=1)
            lidar_pts = lidar_pts[r > LIDAR_MIN_RANGE]
            pts_w = (Rw @ lidar_pts.T).T + T
            all_pts.append(pts_w)

        # Depth+Semantic -> world (only if present)
        if "depth_bgra" in data.files and "sem_bgra" in data.files:
            depth_bgra = data["depth_bgra"].astype(np.uint8)
            sem_bgra = data["sem_bgra"].astype(np.uint8)

            depth_m = decode_depth_meters(depth_bgra)
            sem_id = sem_bgra[:, :, 2]

            depth_s = depth_m[::PIXEL_STRIDE, ::PIXEL_STRIDE]
            sem_s   = sem_id[::PIXEL_STRIDE, ::PIXEL_STRIDE]

            mask = (depth_s > MIN_DEPTH) & (depth_s < MAX_DEPTH) & np.isin(sem_s, list(STATIC_CLASSES))
            if mask.sum() > 500:
                v, u = np.where(mask)
                z = depth_s[v, u].astype(np.float32)

                u = (u * PIXEL_STRIDE).astype(np.float32)
                v = (v * PIXEL_STRIDE).astype(np.float32)

                Xc = z
                Yc = (u - cx) * z / fx
                Zc = -(v - cy) * z / fy
                pts_cam = np.stack([Xc, Yc, Zc], axis=1).astype(np.float32)

                pts_veh = (Rc @ pts_cam.T).T + Tc
                pts_w = (Rw @ pts_veh.T).T + T

                dxy = np.linalg.norm(pts_w[:, :2] - T[:2], axis=1)
                keep = (dxy > 1.0) & (pts_w[:, 2] > -2.0) & (pts_w[:, 2] < 40.0)
                pts_w = pts_w[keep]

                if pts_w.shape[0] > 0:
                    pcd_f = o3d.geometry.PointCloud()
                    pcd_f.points = o3d.utility.Vector3dVector(pts_w)
                    pcd_f = pcd_f.voxel_down_sample(0.20)
                    all_pts.append(np.asarray(pcd_f.points))

        if i % 50 == 0:
            print(f"  processed {i}/{len(files)}")

    if not all_pts:
        raise RuntimeError("No points accumulated.")

    pts = np.vstack(all_pts)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)

    pcd = pcd.voxel_down_sample(FINAL_VOXEL)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    o3d.io.write_point_cloud(OUT, pcd)
    print(f"✅ Saved: {OUT}")
    o3d.visualization.draw_geometries([pcd])

if __name__ == "__main__":
    main()
