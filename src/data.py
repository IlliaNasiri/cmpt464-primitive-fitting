"""Load a reference shape, in the normalized frame of the sdf samples (roughly [-1, 1])."""
import numpy as np
import trimesh

DATA_DIR = "context/5_shapes/reference_models_processed"


def load_shape(name, data_dir=DATA_DIR, seed=0):
    """SDF samples are split in half: one half to fit on, the other held out for evaluation."""
    d = np.load(f"{data_dir}/{name}/voxel_and_sdf.npz")
    pts, vals = d["sdf_points"].astype(np.float32), d["sdf_values"].astype(np.float32)  # sdf < 0 inside
    fit, held_out = np.split(np.random.default_rng(seed).permutation(len(pts)), 2)
    return {
        "surface": np.asarray(trimesh.load(f"{data_dir}/{name}/surface_points.ply").vertices, dtype=np.float32),
        "fit_points": pts[fit], "fit_sdf": vals[fit],
        "test_points": pts[held_out], "test_sdf": vals[held_out],
        "voxels": d["voxels"].transpose(1, 0, 2),  # 64^3 occupancy over [-1, 1]^3, stored [y, x, z], returned [x, y, z]
    }
