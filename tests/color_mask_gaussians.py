#!/usr/bin/env python3
"""Color the 2D Gaussians that contribute to a hand-drawn image mask."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def find_checkpoint(model_dir, iteration):
    point_cloud_dir = model_dir / "point_cloud"
    if iteration is None:
        directories = point_cloud_dir.glob("iteration_*")
        iterations = [int(folder.name.split("_")[-1]) for folder in directories
                      if folder.name.split("_")[-1].isdigit() and (folder / "point_cloud.ply").is_file()]
        if not iterations:
            raise ValueError(f"No Gaussian checkpoints found in {point_cloud_dir}")
        iteration = max(iterations)
    checkpoint = point_cloud_dir / f"iteration_{iteration}" / "point_cloud.ply"
    if not checkpoint.is_file():
        raise ValueError(f"Checkpoint does not exist: {checkpoint}")
    return checkpoint


def load_camera_record(model_dir, name):
    with (model_dir / "cameras.json").open() as file:
        records = json.load(file)
    matches = [record for record in records if record["img_name"] == name]
    if not matches:
        matches = [record for record in records if Path(record["img_name"]).name == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one camera for {name!r}, found {len(matches)}. "
                         "Use --image-name with the exact img_name in cameras.json.")
    return matches[0]


def read_mask(path, camera_record):
    expected = camera_record["width"], camera_record["height"]
    with Image.open(path) as image:
        if image.size != expected:
            raise ValueError(f"Mask size is {image.size}, expected {expected} for {camera_record['img_name']}")
        mask = np.asarray(image.convert("L")) > 0
    if not mask.any():
        raise ValueError(f"Mask has no foreground pixels: {path}")
    return torch.from_numpy(mask)


def read_source_rgb(path, camera_record):
    expected = camera_record["width"], camera_record["height"]
    with Image.open(path) as image:
        if image.size != expected:
            raise ValueError(f"Source image size is {image.size}, expected {expected} for {camera_record['img_name']}")
        return torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)


def make_camera(record):
    from scene.cameras import MiniCam
    from utils.graphics_utils import focal2fov, getProjectionMatrix

    width, height = record["width"], record["height"]
    fovx, fovy = focal2fov(record["fx"], width), focal2fov(record["fy"], height)
    c2w = np.eye(4)
    c2w[:3, :3] = record["rotation"]
    c2w[:3, 3] = record["position"]
    view = torch.tensor(np.linalg.inv(c2w).T, device="cuda", dtype=torch.float32)
    near, far = 0.01, 100.0
    projection = getProjectionMatrix(near, far, fovx, fovy).T.cuda()
    return MiniCam(width, height, fovy, fovx, near, far, view, view @ projection)


def mask_votes(camera, gaussians, pipeline, bg, mask, source_rgb=None):
    from gaussian_renderer import render

    colors = torch.zeros_like(gaussians.get_xyz, requires_grad=True)
    image = render(camera, gaussians, pipeline, bg, override_color=colors)["render"]
    mask = mask.to(image)
    # Each color gradient sums alpha * transmittance over its chosen pixels.
    channels = torch.stack((mask, torch.ones_like(mask), torch.zeros_like(mask)))
    (weights,) = torch.autograd.grad(image, colors, grad_outputs=channels,
                                     retain_graph=source_rgb is not None)
    color_sums = None
    if source_rgb is not None:
        masked_rgb = (source_rgb.to(image) / 255.0) * mask
        (color_sums,) = torch.autograd.grad(image, colors, grad_outputs=masked_rgb)
    return weights[:, 0], weights[:, 1], color_sums


def write_new_file(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish the complete file without overwriting an existing result.
    with tempfile.NamedTemporaryFile(dir=path.parent) as file:
        write(file)
        file.flush()
        os.link(file.name, path)


def load_gaussian_checkpoint(checkpoint):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run this script in the 2DGS training environment with GPU access.")

    from plyfile import PlyData
    from scene.gaussian_model import GaussianModel

    ply = PlyData.read(str(checkpoint), mmap="c")
    vertices = ply["vertex"].data
    rest_fields = [field for field in vertices.dtype.names if field.startswith("f_rest_")]
    degree = math.isqrt(len(rest_fields) // 3 + 1) - 1
    if len(rest_fields) != 3 * ((degree + 1) ** 2 - 1):
        raise ValueError(f"Invalid spherical harmonic coefficient count in {checkpoint}")
    if len(vertices) == 0:
        raise ValueError(f"Empty Gaussian checkpoint: {checkpoint}")
    gaussians = GaussianModel(degree)
    gaussians.load_ply(str(checkpoint))
    return ply, gaussians, rest_fields


def run(args):
    checkpoint = find_checkpoint(args.model_path, args.iteration)
    record = load_camera_record(args.model_path, args.image_name or args.mask.stem)
    mask = read_mask(args.mask, record)
    source_rgb = read_source_rgb(args.source_image, record) if args.source_image is not None else None
    for path in (args.output, args.preview):
        if path is not None and path.exists():
            raise FileExistsError(f"Output already exists: {path}")

    ply, gaussians, rest_fields = load_gaussian_checkpoint(checkpoint)
    from gaussian_renderer import render
    from utils.sh_utils import RGB2SH

    vertices = ply["vertex"].data
    camera = make_camera(record)
    pipeline = SimpleNamespace(compute_cov3D_python=False, depth_ratio=0.0)
    bg = gaussians.get_xyz.new_zeros(3)

    print(f"Checkpoint: {checkpoint}", flush=True)
    print(f"Camera: {record['img_name']} ({mask.shape[1]} × {mask.shape[0]}), "
          f"foreground pixels: {mask.sum().item():,}", flush=True)
    if args.source_image is not None:
        print(f"Source RGB: {args.source_image}", flush=True)
    foreground, total, color_sums = mask_votes(camera, gaussians, pipeline, bg, mask, source_rgb)
    score = foreground / total.clamp_min(1e-8)
    selected = (foreground >= args.min_weight) & (score >= args.threshold)
    count = selected.sum().item()
    if count == 0:
        raise ValueError("No Gaussians passed the thresholds. Check the camera and mask, or lower the thresholds.")
    selected_weights = foreground[selected]
    selected_weight = selected_weights.sum().item()
    print(f"Selected {count:,} / {len(vertices):,} Gaussians, "
          f"covering {selected_weight / foreground.sum().item():.1%} of the mask's rendered weight.", flush=True)

    if color_sums is None:
        rgb = bg.new_tensor([1.0, 1.0, 0.0]).expand(count, -1)
    else:
        rgb = (color_sums[selected] / selected_weights[:, None]).clamp(0, 1)
    # The DC term stores the RGB, with higher-order terms cleared for the edited Gaussians.
    dc = RGB2SH(rgb)
    selected_rows = selected.cpu().numpy()
    for channel, value in enumerate(dc.cpu().numpy().T):
        vertices[f"f_dc_{channel}"][selected_rows] = value
    for field in rest_fields:
        vertices[field][selected_rows] = 0
    write_new_file(args.output, ply.write)
    print(f"Saved model: {args.output}", flush=True)

    if args.preview is not None:
        with torch.no_grad():
            gaussians._features_dc[selected, 0, :] = dc
            gaussians._features_rest[selected] = 0
            image = render(camera, gaussians, pipeline, bg)["render"]
            pixels = (image.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        write_new_file(args.preview, lambda file: Image.fromarray(pixels).save(file, format="PNG"))
        print(f"Saved preview: {args.preview}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask", type=Path, help="Binary PNG at the source camera's image size")
    parser.add_argument("-m", "--model-path", type=Path, required=True, help="Trained 2DGS model directory")
    parser.add_argument("-o", "--output", type=Path, required=True, help="New Gaussian PLY to write")
    parser.add_argument("--preview", type=Path, help="Optional PNG rendered from the mask camera")
    parser.add_argument("--source-image", type=Path, help="Use RGB from this aligned image instead of yellow")
    parser.add_argument("--image-name", help="Camera img_name if it differs from the mask filename stem")
    parser.add_argument("--iteration", type=int, help="Checkpoint iteration, defaulting to the latest")
    parser.add_argument("--threshold", type=float, default=0.5, help="Minimum fraction of each Gaussian's visible weight inside the mask")
    parser.add_argument("--min-weight", type=float, default=0.05, help="Minimum accumulated Gaussian weight inside the mask")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1]")
    if not math.isfinite(args.min_weight) or args.min_weight <= 0:
        parser.error("--min-weight must be finite and positive")
    if args.output.suffix.lower() != ".ply" or (args.preview and args.preview.suffix.lower() != ".png"):
        parser.error("--output must end in .ply and --preview must end in .png")
    try:
        run(args)
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
