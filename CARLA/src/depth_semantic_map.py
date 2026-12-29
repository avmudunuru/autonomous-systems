#!/usr/bin/env python3
import os
import glob
import numpy as np
import open3d as o3d

###################################
# CONFIG (fast but still “full map”)
###################################
DATA = "depth_semantic_data"
DEPTH_DIR = os.path.join(DATA, "depth")
SEM_DIR = os.path.join(DATA, "semantic")
POSE_FILE = os.path.join(DATA, "poses.txt")
OUT = "depth_semantic_map.ply"

WIDTH, HEIGHT = 1280, 720
FOV = 90.0

# Speed/quality knobs (recommended)
FRAME_STRIDE = 2
PIXEL_STRIDE = 2
EARLY_VOXEL = 0.20
FINAL_VOXEL = 0.22

MIN_DEPTH = 1.5
MAX_DEPTH = 80.0

# Camera mount (must match collection)
CAM_X, CAM_Y, CAM_Z = 1.5, 0.0, 1.7
CAM_PITCH = 0.0

###################################
fx = fy = WIDTH / (2.0 * np.tan(np.deg2rad(FOV / 2.0)))
cx, cy = WIDTH / 2.0, HEIGHT / 2.0

def rot_from_rpy(roll, pitch, yaw):
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy_, sy_ = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
    Ry = np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
    Rz = np.array([[cy_,-sy_,0],[sy_,cy_,0],[0,0,1]])
    return Rz @ Ry @ Rx

def decode_depth_meters(raw_bgra):
    r = raw_bgra[:, :, 2].astype(np.float32)
    g = raw_bgra[:, :, 1].astype(np.float32)
    b = raw_bgra[:, :, 0].astype(np.float32)
    depth_norm = (r + g*256.0 + b*256.0*256.0) / (256.0**3 - 1.0)
    return depth_norm * 1000.0

def load_poses():
    poses = {}
    with open(POSE_FILE, "r") as f:
        for line in f:
            fr, x, y, z, r, p, yaw = line.split()
            poses[int(fr)] = (
                np.array([float(x), float(y), float(z)], dtype=np.float32),
                np.deg2rad([float(r), float(p), float(yaw)]).astype(np.float32)
            )
    return poses

def main():
    poses = load_poses()

    # Keep static structure classes
    STATIC_CLASSES = {1,2,5,6,7,8,9,11,12,14,15,16,17,18,19,22}

    depth_files = sorted(glob.glob(os.path.join(DEPTH_DIR, "depth_*.npy")))[::FRAME_STRIDE]
    print(f"Processing {len(depth_files)} frames (FRAME_STRIDE={FRAME_STRIDE})")

    Rc = rot_from_rpy(0.0, np.deg2rad(CAM_PITCH), 0.0).astype(np.float32)
    Tc = np.array([CAM_X, CAM_Y, CAM_Z], dtype=np.float32)

    all_pts = []

    for i, df in enumerate(depth_files):
        frame = int(os.path.basename(df).split("_")[1].split(".")[0])
        sf = os.path.join(SEM_DIR, f"sem_{frame:06d}.npy")
        if frame not in poses or not os.path.exists(sf):
            continue

        depth_raw = np.load(df)
        sem_raw = np.load(sf)

        depth_m = decode_depth_meters(depth_raw)
        sem_id = sem_raw[:, :, 2].astype(np.uint8)

        # subsample pixels
        depth_m_s = depth_m[::PIXEL_STRIDE, ::PIXEL_STRIDE]
        sem_id_s  = sem_id[::PIXEL_STRIDE, ::PIXEL_STRIDE]

        mask = (depth_m_s > MIN_DEPTH) & (depth_m_s < MAX_DEPTH) & np.isin(sem_id_s, list(STATIC_CLASSES))
        if mask.sum() < 500:
            continue

        v, u = np.where(mask)
        z = depth_m_s[v, u].astype(np.float32)

        # map subsampled indices back to full-res pixel coords
        u = (u * PIXEL_STRIDE).astype(np.float32)
        v = (v * PIXEL_STRIDE).astype(np.float32)

        Xc = z
        Yc = (u - cx) * z / fx
        Zc = -(v - cy) * z / fy
        pts_cam = np.stack([Xc, Yc, Zc], axis=1).astype(np.float32)

        # cam -> vehicle
        pts_veh = (Rc @ pts_cam.T).T + Tc

        # vehicle -> world
        T, A = poses[frame]
        Rw = rot_from_rpy(A[0], A[1], A[2]).astype(np.float32)
        pts_w = (Rw @ pts_veh.T).T + T

        # early cleanup (keeps buildings)
        dxy = np.linalg.norm(pts_w[:, :2] - T[:2], axis=1)
        keep = (dxy > 1.0) & (pts_w[:, 2] > -2.0) & (pts_w[:, 2] < 40.0)
        pts_w = pts_w[keep]
        if pts_w.shape[0] == 0:
            continue

        # early voxel downsample (big speedup)
        pcd_frame = o3d.geometry.PointCloud()
        pcd_frame.points = o3d.utility.Vector3dVector(pts_w)
        pcd_frame = pcd_frame.voxel_down_sample(EARLY_VOXEL)
        all_pts.append(np.asarray(pcd_frame.points))

        if i % 25 == 0:
            print(f"  processed {i}/{len(depth_files)}")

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
