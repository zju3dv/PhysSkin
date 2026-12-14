"""Predict PhysSkin fields on mesh vertices without precomputed latents."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
import torch
import trimesh

from .checkpoint import CHECKPOINT_DIR, load_model, predict_weights
from .shape_encoder import DEFAULT_ENCODER, load_shape_encoder

DEFAULT_MODELS = {
    "shapenet": CHECKPOINT_DIR / "physskin_shapenet_epoch10.pt",
    "rignet": CHECKPOINT_DIR / "physskin_rignet_epoch150.pt",
}


def _device_arg(value: str) -> str:
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return value


def load_mesh(path):
    path = Path(path).expanduser()
    if path.suffix.lower() == ".obj":
        # Grouping an OBJ by material or UV seam can duplicate its vertices.
        # Keep the original position indices, even for multi-part objects.
        geometry = io.BytesIO()
        with path.open("rb") as stream:
            for line in stream:
                fields = line.partition(b"#")[0].split()
                if not fields:
                    continue
                if fields[0] == b"v":
                    geometry.write(b" ".join(fields[:4]) + b"\n")
                elif fields[0] == b"f":
                    indices = (v.partition(b"/")[0] for v in fields[1:])
                    geometry.write(b"f " + b" ".join(indices) + b"\n")
        geometry.seek(0)
        mesh = trimesh.load(geometry, file_type="obj", maintain_order=True,
                            process=False, force="mesh", skip_materials=True)
    else:
        mesh = trimesh.load(path, process=False, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty or not len(mesh.faces):
        raise ValueError(f"Expected a nonempty triangle mesh in {path}")
    if not np.isfinite(mesh.vertices).all():
        raise ValueError("Mesh contains non-finite vertices")
    if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        raise ValueError("Face indices are out of bounds")
    if not np.isfinite(mesh.area) or mesh.area <= 0:
        raise ValueError("Mesh has no usable surface area")
    return mesh


def normalize_points(points):
    """Center an axis-aligned bounding box and scale its longest side to 2."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    half_extent = (hi - lo).max() * 0.5
    if not np.isfinite(half_extent) or half_extent <= 0:
        raise ValueError("Invalid bounding box")
    return (points - (hi + lo) * 0.5) / half_extent


def sample_points_and_normals(mesh, seed=42):
    import open3d as o3d

    points, _ = trimesh.sample.sample_surface(mesh, 8192, seed=seed)
    points = normalize_points(points)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
    )
    return points.astype(np.float32), np.asarray(cloud.normals, dtype=np.float32)


@torch.inference_mode()
def predict_mesh(mesh, model, encoder, chunk_size=4096, seed=42):
    """Predict fields for one mesh using models already on the same device."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    device = next(model.parameters()).device
    points, normals = sample_points_and_normals(mesh, seed)
    latents = encoder(
        torch.as_tensor(points, device=device).unsqueeze(0),
        torch.as_tensor(normals, device=device).unsqueeze(0),
    )
    # Query in mesh coordinates scaled to the training domain. The encoder
    # normalizes its sampled cloud separately, as in dataset preprocessing.
    vertices = np.asarray(mesh.vertices)
    queries = torch.as_tensor(normalize_points(vertices), dtype=torch.float32, device=device)
    weights = predict_weights(model, latents, queries, chunk_size=chunk_size)
    return {
        "vertices": vertices,
        "faces": np.asarray(mesh.faces),
        "weights": weights.cpu().numpy(),
    }


def infer_mesh(mesh_path, model_name="shapenet", device="auto", chunk_size=4096,
               seed=42, checkpoint=None, encoder_checkpoint=DEFAULT_ENCODER):
    """Load a pretrained pair and return vertices, faces and per-vertex weights."""
    device = _device_arg(device)
    mesh = load_mesh(mesh_path)
    model, _ = load_model(checkpoint or DEFAULT_MODELS[model_name], device)
    encoder = load_shape_encoder(encoder_checkpoint, device)
    return predict_mesh(mesh, model, encoder, chunk_size, seed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mesh", type=Path, help="Input mesh, e.g. an OBJ or PLY file")
    p.add_argument("--model", choices=tuple(DEFAULT_MODELS), default="shapenet")
    p.add_argument("--output", type=Path, default=Path("weights.npz"))
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    p.add_argument("--chunk-size", type=int, default=4096)
    p.add_argument("--seed", type=int, default=42, help="Surface sampling seed")
    p.add_argument("--checkpoint", type=Path, help="Override the selected model")
    p.add_argument("--encoder-checkpoint", type=Path, default=DEFAULT_ENCODER)
    args = p.parse_args()
    if args.output.suffix != ".npz":
        p.error("--output must end in .npz")
    if args.chunk_size <= 0:
        p.error("--chunk-size must be positive")
    result = infer_mesh(
        args.mesh, model_name=args.model, device=args.device, chunk_size=args.chunk_size,
        seed=args.seed, checkpoint=args.checkpoint, encoder_checkpoint=args.encoder_checkpoint,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **result)
    print(f"Saved {args.output} with weights {result['weights'].shape}")


if __name__ == "__main__":
    main()
