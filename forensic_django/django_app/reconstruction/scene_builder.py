"""
reconstruction/scene_builder.py

Main entry point for 3D crime scene reconstruction.
Called by Django views when an investigator requests
a 3D reconstruction of a crime scene image.

Pipeline:
  2D crime scene image
       ↓
  Depth estimation (Depth Anything v2)
       ↓
  Point cloud generation (Open3D)
       ↓
  Floor segmentation (RANSAC)
       ↓
  Evidence clustering (DBSCAN)
       ↓
  3D bounding boxes around each cluster
       ↓
  Export as .ply file
       ↓
  Django serves it → Three.js renders in browser
"""

import os
import numpy as np
from pathlib import Path
from django.conf import settings


# ── Output directories ────────────────────────────────────────────────────────
OUTPUT_DIR       = Path(settings.MEDIA_ROOT) / 'scenes'
POINTCLOUD_DIR   = OUTPUT_DIR / 'pointclouds'
MESH_DIR         = OUTPUT_DIR / 'meshes'


def ensure_dirs():
    """Create output directories if they don't exist."""
    POINTCLOUD_DIR.mkdir(parents=True, exist_ok=True)
    MESH_DIR.mkdir(parents=True, exist_ok=True)


# ── Step 1: Estimate depth from 2D image ─────────────────────────────────────
def estimate_depth(image_path: str) -> np.ndarray:
    """
    Convert a 2D crime scene image into a depth map
    using Depth Anything V2 Small.

    How it works:
      1. Load the crime scene photo
      2. Pass it through the neural network
      3. Network predicts how far each pixel is from camera
      4. Returns a 2D array — same size as image
         where each value = estimated depth at that pixel

    Returns numpy array shape (H, W) with float32 depth values.
    """
    try:
        from transformers import pipeline as hf_pipeline
        from PIL import Image as PILImage

        print("[depth] Loading Depth Anything V2 Small...")

        pipe  = hf_pipeline(
            task="depth-estimation",
            model="depth-anything/Depth-Anything-V2-Small-hf",
        )

        image       = PILImage.open(image_path).convert("RGB")
        result      = pipe(image)

        # result["depth"] is a PIL Image — convert to numpy float32
        depth_pil   = result["depth"]
        depth_array = np.array(depth_pil).astype(np.float32)

        # Normalise to 0.0 — 1.0 range for Open3D
        d_min = depth_array.min()
        d_max = depth_array.max()
        if d_max > d_min:
            depth_array = (depth_array - d_min) / (d_max - d_min)

        print(f"[depth] Depth map: {depth_array.shape} "
              f"min={depth_array.min():.3f} max={depth_array.max():.3f}")
        return depth_array

    except Exception as e:
        print(f"[depth] Depth Anything failed: {e}")
        print("[depth] Using gradient fallback...")
        return _gradient_depth(image_path)

def _gradient_depth(image_path: str) -> np.ndarray:
    """
    Fallback depth estimation using image gradients.
    Darker regions are assumed to be further away.
    Good enough for demo — replace with Depth Anything for production.
    """
    import cv2
    img  = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img  = cv2.resize(img, (320, 240))
    img  = img.astype(np.float32) / 255.0

    # Invert brightness to approximate depth
    # (darker areas tend to be further away in many scenes)
    depth = 1.0 - img

    # Smooth to reduce noise
    depth = cv2.GaussianBlur(depth, (5, 5), 0)
    return depth


# ── Step 2: Generate point cloud from depth map ───────────────────────────────
def depth_to_pointcloud(image_path: str, depth_map: np.ndarray):
    """
    Convert image + depth map into an Open3D point cloud.
    Each pixel becomes a 3D point at position (x, y, depth).
    """
    import open3d as o3d
    import cv2

    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (depth_map.shape[1], depth_map.shape[0]))

    h, w = depth_map.shape

    # Camera intrinsics (approximate for unknown camera)
    fx = fy = w
    cx = w / 2
    cy = h / 2

    points = []
    colors = []

    # Convert each pixel to 3D point
    for v in range(0, h, 2):        # step=2 for performance
        for u in range(0, w, 2):
            z = float(depth_map[v, u])
            if z < 0.01:            # skip near-zero depth
                continue
            x = (u - cx) * z / fx
            y = (v - cy) * z / fy
            points.append([x, y, z])
            colors.append(img[v, u] / 255.0)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.array(points))
    pcd.colors = o3d.utility.Vector3dVector(np.array(colors))

    # Downsample for performance
    pcd = pcd.voxel_down_sample(voxel_size=0.02)
    return pcd


# ── Step 3: RANSAC floor segmentation ────────────────────────────────────────
def segment_floor(pcd):
    """
    Use RANSAC to find and remove the floor plane.
    Returns (objects_pcd, floor_pcd) separately.
    """
    import open3d as o3d

    print("[scene_builder] Running RANSAC floor segmentation...")

    plane_model, inliers = pcd.segment_plane(
        distance_threshold=0.02,    # points within 2cm of plane = floor
        ransac_n=3,                 # 3 points define a plane
        num_iterations=1000,        # tries 1000 random plane fits
    )

    floor_pcd   = pcd.select_by_index(inliers)
    objects_pcd = pcd.select_by_index(inliers, invert=True)

    print(f"[scene_builder] Floor: {len(inliers)} points | "
          f"Objects: {len(objects_pcd.points)} points")

    return objects_pcd, floor_pcd


# ── Step 4: DBSCAN clustering ─────────────────────────────────────────────────
def cluster_objects(objects_pcd):
    """
    Use DBSCAN to group nearby points into clusters.
    Each cluster likely represents one physical object.
    Returns list of (cluster_pcd, bbox) tuples.
    """
    import open3d as o3d
    import numpy as np

    print("[scene_builder] Running DBSCAN clustering...")

    labels = np.array(objects_pcd.cluster_dbscan(
        eps=0.05,               # points within 5cm = same cluster
        min_points=10,          # minimum 10 points to form cluster
        print_progress=False,
    ))

    max_label = labels.max() if len(labels) > 0 else -1
    print(f"[scene_builder] Found {max_label + 1} object clusters")

    clusters = []
    for i in range(max_label + 1):
        indices     = np.where(labels == i)[0]
        cluster_pcd = objects_pcd.select_by_index(indices)

        if len(cluster_pcd.points) < 10:
            continue

        # Create 3D bounding box around cluster
        bbox = cluster_pcd.get_axis_aligned_bounding_box()
        bbox.color = (1, 0, 0)     # red bounding boxes

        clusters.append({
            'id':      i,
            'pcd':     cluster_pcd,
            'bbox':    bbox,
            'size':    len(cluster_pcd.points),
            'center':  bbox.get_center().tolist(),
            'extent':  bbox.get_extent().tolist(),
        })

    return clusters


# ── Step 5: Export to .ply file ───────────────────────────────────────────────
def export_scene(pcd, clusters, scene_name: str) -> str:
    """
    Save the point cloud as a .ply file.
    Returns the file path for Django to serve.
    """
    import open3d as o3d

    ensure_dirs()
    out_path = POINTCLOUD_DIR / f"{scene_name}.ply"

    o3d.io.write_point_cloud(str(out_path), pcd)
    print(f"[scene_builder] Saved point cloud: {out_path}")
    return str(out_path)


# ── MAIN PIPELINE ─────────────────────────────────────────────────────────────
def reconstruct_scene(image_path: str, case_id: int) -> dict:
    """
    Full reconstruction pipeline.
    Called by Django view with path to crime scene image.

    Returns dict with:
        ply_path     — path to the .ply point cloud file
        ply_url      — URL Django can serve to the browser
        num_clusters — number of object clusters found
        clusters     — list of cluster metadata
        success      — True if reconstruction succeeded
    """
    import traceback

    try:
        scene_name = f"case_{case_id}_{Path(image_path).stem}"

        print(f"[scene_builder] Starting reconstruction: {scene_name}")

        # 1. Estimate depth
        depth_map = estimate_depth(image_path)

        # 2. Generate point cloud
        pcd = depth_to_pointcloud(image_path, depth_map)
        print(f"[scene_builder] Point cloud: {len(pcd.points)} points")

        # 3. Segment floor
        objects_pcd, floor_pcd = segment_floor(pcd)

        # 4. Cluster objects
        clusters = cluster_objects(objects_pcd)

        # 5. Export
        ply_path = export_scene(objects_pcd, clusters, scene_name)

        # Build media URL
        media_root = str(settings.MEDIA_ROOT)
        relative   = ply_path.replace(media_root, '').replace('\\', '/').lstrip('/')
        ply_url    = f"{settings.MEDIA_URL}{relative}"

        return {
            'success':     True,
            'ply_path':    ply_path,
            'ply_url':     ply_url,
            'scene_name':  scene_name,
            'num_clusters': len(clusters),
            'total_points': len(objects_pcd.points),
            'clusters': [
                {
                    'id':     c['id'],
                    'size':   c['size'],
                    'center': c['center'],
                    'extent': c['extent'],
                }
                for c in clusters
            ],
        }

    except Exception as e:
        print(f"[scene_builder] Reconstruction failed: {e}")
        traceback.print_exc()
        return {
            'success':  False,
            'error':    str(e),
            'ply_path': None,
            'ply_url':  None,
        }