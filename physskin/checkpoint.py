"""Checkpoint loading and batched skinning-weight inference."""

from pathlib import Path

import numpy as np
import torch

from .model import PhysSkinPointShapeHandleModel


CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"


def load_checkpoint(path):
    """Load tensor checkpoints and diagnose missing Git LFS downloads."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint {path}. Run git lfs pull in PhysSkin.")
    with path.open("rb") as stream:
        if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError(f"{path} is a Git LFS pointer. Run git lfs pull in PhysSkin.")
    return torch.load(path, map_location="cpu", weights_only=True)


def load_model(checkpoint_path, device="cuda"):
    checkpoint = load_checkpoint(checkpoint_path)
    config = checkpoint["config"]
    model = PhysSkinPointShapeHandleModel(
        spatial_dimensions=3,
        layer_width=config["layer_width"],
        num_handles=config["num_handles"],
        num_layers=config["model_layers"],
        multires=config["multires"],
        num_self_attn=config["num_self_attn"],
        num_handle_tokens=config.get(
            "num_handle_tokens", config["num_handles"]
        ),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return model, config


def load_latents(latent_path, device="cuda"):
    values = np.load(Path(latent_path).expanduser().resolve())["latents"]
    return torch.tensor(values, dtype=torch.float32, device=device)


@torch.no_grad()
def predict_weights(model, latents: torch.Tensor, points: torch.Tensor,
                    chunk_size=None):
    """Predict globally normalized weights.

    The default evaluates all points together, exactly like the research
    notebook. Set ``chunk_size`` only when memory is constrained; raw fields
    are then concatenated before the same global normalization is applied.
    """
    model.set_latent_feature(latents)
    if chunk_size is None:
        return model(points)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    raw_chunks = [
        model.forward_raw_weights(points[start:start + chunk_size])
        for start in range(0, points.shape[0], chunk_size)
    ]
    weights = torch.cat(raw_chunks, dim=0)
    weights = weights / (weights.norm(dim=0, keepdim=True) + 1e-8)
    rigid = torch.ones(
        weights.shape[0], 1, device=weights.device, dtype=weights.dtype
    )
    rigid = rigid / rigid.norm(dim=0, keepdim=True)
    return torch.cat([weights, rigid], dim=1)
