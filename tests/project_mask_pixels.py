#!/usr/bin/env python3
"""Project each marked photo pixel onto the model as a small colored 2D Gaussian."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from color_mask_gaussians import (
    find_checkpoint,
    load_camera_record,
    load_gaussian_checkpoint,
    make_camera,
    read_mask,
    read_source_rgb,
    write_new_file,
)


def projected_splats(record, x, y, depth, world_normals, depth_bias, min_view_cos=0.15):
    from scipy.spatial.transform import Rotation

    fx, fy = record["fx"], record["fy"]
    cx, cy = (record["width"] - 1) / 2, (record["height"] - 1) / 2
    rotation = np.asarray(record["rotation"])
    rays = np.column_stack(((x - cx) / fx, (y - cy) / fy, np.ones_like(depth)))
    z = depth * (1 - depth_bias)
    xyz = (rays * z[:, None]) @ rotation.T + record["position"]

    # Differentiate the pixel ray's intersection with the local tangent plane.
    normals = world_normals @ rotation
    cos_limit = min_view_cos * np.linalg.norm(normals, axis=1) * np.linalg.norm(rays, axis=1)
    dot = (normals * rays).sum(axis=1)
    normals[~(np.abs(dot) > cos_limit)] = (0, 0, 1)
    dot = (normals * rays).sum(axis=1)
    tangent_x = (np.array([1, 0, 0]) - rays * (normals[:, :1] / dot[:, None])) * (z / fx)[:, None]
    tangent_y = (np.array([0, 1, 0]) - rays * (normals[:, 1:2] / dot[:, None])) * (z / fy)[:, None]
    axes, scales, _ = np.linalg.svd(np.stack((tangent_x, tangent_y), axis=-1), full_matrices=False)
    normal_axis = np.cross(axes[:, :, 0], axes[:, :, 1])
    world_axes = rotation @ np.concatenate((axes, normal_axis[:, :, None]), axis=2)
    quat_xyzw = Rotation.from_matrix(world_axes).as_quat()
    return xyz, scales, quat_xyzw[:, [3, 0, 1, 2]]


def append_pixels(ply, record, source_rgb, keep, depth, normals, depth_bias):
    from plyfile import PlyData, PlyElement
    from utils.sh_utils import RGB2SH

    y, x = np.nonzero(keep)
    colors = RGB2SH(source_rgb[:, y, x].T.astype(np.float32) / 255.0)
    xyz, scales, rotations = projected_splats(record, x, y, depth[y, x], normals[:, y, x].T, depth_bias)
    original = ply["vertex"]
    additions = np.zeros(len(x), dtype=original.data.dtype)
    for axis, values in zip(("x", "y", "z"), xyz.T):
        additions[axis] = values
    for channel, values in enumerate(colors.T):
        additions[f"f_dc_{channel}"] = values
    # A small footprint makes one color sample resolve at approximately one pixel.
    for axis, values in enumerate(np.log(scales * 0.35).T):
        additions[f"scale_{axis}"] = values
    for axis, values in enumerate(rotations.T):
        additions[f"rot_{axis}"] = values
    additions["opacity"] = np.log(99.0)
    vertex = PlyElement.describe(np.concatenate((original.data, additions)), "vertex", comments=original.comments)
    elements = [vertex if element.name == "vertex" else element for element in ply.elements]
    return PlyData(elements, text=ply.text, byte_order=ply.byte_order, comments=ply.comments, obj_info=ply.obj_info)


@torch.no_grad()
def run(args):
    checkpoint = find_checkpoint(args.model_path, args.iteration)
    record = load_camera_record(args.model_path, args.image_name or args.mask.stem)
    mask = read_mask(args.mask, record).numpy()
    source_rgb = read_source_rgb(args.source_image, record).numpy()
    for path in (args.output, args.preview):
        if path is not None and path.exists():
            raise FileExistsError(f"Output already exists: {path}")

    ply, gaussians, _ = load_gaussian_checkpoint(checkpoint)
    from gaussian_renderer import render

    camera = make_camera(record)
    pipeline = SimpleNamespace(compute_cov3D_python=False, depth_ratio=1.0)
    background = gaussians.get_xyz.new_zeros(3)
    rendered = render(camera, gaussians, pipeline, background)
    alpha = rendered["rend_alpha"][0].cpu().numpy()
    depth = rendered["surf_depth"][0].cpu().numpy()
    normals = rendered["rend_normal"].cpu().numpy()
    del rendered

    # The CUDA rasterizer rejects depths below 0.2 in camera coordinates.
    keep = mask & (alpha >= 0.5) & np.isfinite(depth) & (depth * (1 - args.depth_bias) > 0.2)
    count = np.count_nonzero(keep)
    if count == 0:
        raise ValueError("No marked pixels have a valid visible surface in this model.")
    colored = append_pixels(ply, record, source_rgb, keep, depth, normals, args.depth_bias)
    write_new_file(args.output, colored.write)
    print(f"Saved {args.output} with {count:,} direct RGB samples from {mask.sum():,} marked pixels. "
          f"Surface depth range: {depth[keep].min():.4f}–{depth[keep].max():.4f}", flush=True)

    if args.preview is not None:
        del colored, ply
        gaussians.load_ply(str(args.output))
        image = render(camera, gaussians, pipeline, background)["render"]
        pixels = (image.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        write_new_file(args.preview, lambda file: Image.fromarray(pixels).save(file, format="PNG"))
        print(f"Saved preview: {args.preview}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask", type=Path, help="Binary PNG at the source camera's image size")
    parser.add_argument("-m", "--model-path", type=Path, required=True)
    parser.add_argument("--source-image", type=Path, required=True, help="Photo aligned with the mask")
    parser.add_argument("-o", "--output", type=Path, required=True, help="New PLY with appended pixel Gaussians")
    parser.add_argument("--preview", type=Path, help="Optional PNG rendered from the mask camera")
    parser.add_argument("--iteration", type=int, help="Checkpoint iteration, defaulting to the latest")
    parser.add_argument("--image-name", help="Camera img_name if it differs from the mask filename stem")
    parser.add_argument("--depth-bias", type=float, default=0.01,
                        help="Fraction of surface depth to move each new Gaussian toward the camera")
    args = parser.parse_args()
    if not 0 <= args.depth_bias < 1:
        parser.error("--depth-bias must be in [0, 1)")
    if args.output.suffix.lower() != ".ply" or (args.preview and args.preview.suffix.lower() != ".png"):
        parser.error("--output must end in .ply and --preview must end in .png")
    try:
        run(args)
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
