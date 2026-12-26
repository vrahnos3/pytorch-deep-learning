import json
import torch
import numpy as np


def read_json(json_file):
    with open(json_file, "r") as f:
        meta = json.load(f)
        f.close()
        frames = meta["frames"]
        frames_sorted = sorted(frames, key=lambda x: x["file_path"])
        poses = np.array([np.array(frame["transform_matrix"]) for frame in frames_sorted])

        return poses


def rotation_matrix_between(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute the rotation matrix that rotates vector a to vector b.

    Args:
        a: The vector to rotate.
        b: The vector to rotate to.
    Returns:
        The rotation matrix.
    """
    a = a / torch.linalg.norm(a)
    b = b / torch.linalg.norm(b)
    v = torch.cross(a, b, dim=0)  # Axis of rotation.

    # Handle cases where `a` and `b` are parallel.
    eps = 1e-6
    if torch.sum(torch.abs(v)) < eps:
        x = torch.tensor([1.0, 0, 0], dtype=a.dtype, device=a.device) if abs(a[0]) < eps else torch.tensor([0, 1.0, 0], dtype=a.dtype, device=a.device)
        v = torch.cross(a, x, dim=0)

    v = v / torch.linalg.norm(v)
    skew_sym_mat = torch.tensor(
        [
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0],
        ],
        dtype=a.dtype, device=a.device
    )
    theta = torch.acos(torch.clip(torch.dot(a, b), -1, 1))

    # Rodrigues rotation formula. https://en.wikipedia.org/wiki/Rodrigues%27_rotation_formula
    return torch.eye(3, dtype=a.dtype, device=a.device) + torch.sin(theta) * skew_sym_mat + (1 - torch.cos(theta)) * (skew_sym_mat @ skew_sym_mat)


def auto_orient_and_center_poses(poses):
    poses = torch.as_tensor(poses, dtype=torch.float64)  # Convert poses to a PyTorch tensor if it's a NumPy array.
    origins = poses[..., :3, 3]
    mean_origin = torch.mean(origins, dim=0)
    translation = mean_origin
    up = torch.mean(poses[:, :3, 1], dim=0)
    up = up / torch.linalg.norm(up)
    rotation = rotation_matrix_between(up, torch.tensor([0, 0, 1], dtype=up.dtype, device=up.device))
    transform = torch.cat([rotation, rotation @ -translation[..., None]], dim=-1)
    oriented_poses = transform @ poses

    return oriented_poses, transform


def extract_translation_XYZ_from_poses(oriented_poses):
    translations = oriented_poses[:, :, 3]
    translations_np = translations.cpu().numpy()

    return translations_np
