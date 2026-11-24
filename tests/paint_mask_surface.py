#!/usr/bin/env python3
"""Paint masked photo pixels by subdividing the existing 2D Gaussian surfaces."""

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
    mask_votes,
    read_mask,
    read_source_rgb,
    write_new_file,
)
from project_mask_pixels import projected_splats


def sample_grid(bounds, mask):
    """Subdivide cells near the marks down to integer pixel centers."""
    step = 8
    left, top, right, bottom = bounds
    yy, xx = np.mgrid[top // step * step:bottom:step, left // step * step:right:step]
    x, y = xx.ravel(), yy.ravel()
    height, width = mask.shape
    integral = np.pad(mask.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    cells = []
    while step > 1:
        # Refine the neighboring cells too, keeping the coarse kernels off the marks.
        xl, xr = np.clip(x - 2 * step, 0, width), np.clip(x + 3 * step, 0, width)
        yt, yb = np.clip(y - 2 * step, 0, height), np.clip(y + 3 * step, 0, height)
        refine = (integral[yb, xr] - integral[yt, xr] - integral[yb, xl] + integral[yt, xl]) > 0
        cells.append(np.column_stack((x[~refine], y[~refine], np.full((~refine).sum(), step))))
        x, y = x[refine], y[refine]
        step //= 2
        x, y = np.tile(x, 4) + np.repeat([0, step, 0, step], x.size), np.tile(y, 4) + np.repeat([0, 0, step, step], y.size)
    cells.append(np.column_stack((x, y, np.ones(x.size, dtype=int))))
    return np.concatenate(cells)


def project(record, xyz):
    focal = np.array([record["fx"], record["fy"]])
    principal = (np.array([record["width"], record["height"]]) - 1) / 2
    return xyz[:, :2] / xyz[:, 2:] * focal + principal


def subdivide_vertices(vertices, parents, record, mask, source_rgb):
    from scipy.special import expit, logit
    from scipy.spatial.transform import Rotation
    from utils.sh_utils import RGB2SH

    camera_rotation = np.asarray(record["rotation"])
    camera_position = record["position"]
    focal = np.array([record["fx"], record["fy"]])
    principal = (np.array([record["width"], record["height"]]) - 1) / 2
    centers = (np.column_stack([vertices[a][parents] for a in "xyz"]) - camera_position) @ camera_rotation
    rotations = np.column_stack([vertices[f"rot_{i}"][parents] for i in (1, 2, 3, 0)])
    frames = camera_rotation.T @ Rotation.from_quat(rotations).as_matrix()
    scales = np.exp(np.column_stack([vertices[f"scale_{i}"][parents] for i in range(2)]))
    alpha = expit(vertices["opacity"][parents])

    angles = np.arange(64) * (2 * np.pi / 64)
    circle = np.column_stack((np.cos(angles), np.sin(angles))) * 3.4
    perimeter = centers[:, None, :] + (circle[None] * scales[:, None]) @ frames[:, :, :2].transpose(0, 2, 1)
    # Preserve near-plane-crossing primitives instead of truncating their world-space support.
    safe = (perimeter[:, :, 2] > 0.2).all(axis=1)
    projected = project(record, perimeter[safe].reshape(-1, 3))
    if projected.size == 0:
        raise ValueError("No selected surfaces can be subdivided in this view.")
    bounds = (*np.floor(projected.min(0)).astype(int), *np.ceil(projected.max(0) + 1).astype(int))
    left, top, right, bottom = bounds
    if (right - left) * (bottom - top) > 12 * mask.size:
        raise ValueError("Projected surface is too large to subdivide safely.")
    cells = sample_grid(bounds, mask)
    centers_2d = cells[:, :2] + (cells[:, 2:3] - 1) / 2
    rays = np.column_stack(((centers_2d - principal) / focal, np.ones(len(cells))))
    px, py, step = cells.T
    inside = (step == 1) & (px >= 0) & (px < mask.shape[1]) & (py >= 0) & (py < mask.shape[0])
    painted_cells = np.zeros(len(cells), dtype=bool)
    painted_cells[inside] = mask[py[inside], px[inside]]

    children, replaced = [], []
    painted_count = 0
    for parent, center, frame, scale, peak, valid in zip(parents, centers, frames, scales, alpha, safe):
        if not valid:
            continue
        normal = frame[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = (center @ normal) / (rays @ normal)
            local = ((rays * depth[:, None] - center) @ frame[:, :2]) / scale
        parent_alpha = peak * np.exp(-0.5 * (local * local).sum(axis=1))
        keep = np.isfinite(parent_alpha) & (depth > 0.2) & (parent_alpha >= 1 / 255)
        if not (keep & painted_cells).any():
            continue

        child = np.repeat(vertices[parent:parent + 1], keep.sum())
        world_normal = np.broadcast_to(camera_rotation @ normal, (len(child), 3))
        xyz, child_scale, quat = projected_splats(record, *centers_2d[keep].T, depth[keep], world_normal, 0,
                                                  min_view_cos=0)
        # Distribute a parent's optical thickness across the smaller kernels.
        sigma = 0.72 * step[keep]
        unit_mass = 1 / (2 * np.pi * 0.72 ** 2)
        child_alpha = -np.expm1(unit_mass * np.log1p(-np.minimum(parent_alpha[keep], 0.99)))
        for axis, values in zip("xyz", xyz.T):
            child[axis] = values
        for axis, values in enumerate(np.log(child_scale * sigma[:, None]).T):
            child[f"scale_{axis}"] = values
        for axis, values in enumerate(quat.T):
            child[f"rot_{axis}"] = values
        child["opacity"] = logit(child_alpha)
        painted = painted_cells[keep]
        color = RGB2SH(source_rgb[:, py[keep][painted], px[keep][painted]].T.astype(np.float32) / 255.0)
        for channel, values in enumerate(color.T):
            child[f"f_dc_{channel}"][painted] = values
        for field in vertices.dtype.names:
            if field.startswith("f_rest_"):
                child[field][painted] = 0
        children.append(child)
        replaced.append(parent)
        painted_count += painted.sum()

    if not children:
        raise ValueError("The selected surfaces did not intersect the image mask.")
    return np.concatenate(children), np.asarray(replaced), painted_count


def run(args):
    checkpoint = find_checkpoint(args.model_path, args.iteration)
    record = load_camera_record(args.model_path, args.image_name or args.mask.stem)
    mask = read_mask(args.mask, record)
    source_rgb = read_source_rgb(args.source_image, record).numpy()
    for path in (args.output, args.preview):
        if path is not None and path.exists():
            raise FileExistsError(f"Output already exists: {path}")

    ply, gaussians, _ = load_gaussian_checkpoint(checkpoint)
    from gaussian_renderer import render
    from plyfile import PlyData, PlyElement

    camera = make_camera(record)
    pipeline = SimpleNamespace(compute_cov3D_python=False, depth_ratio=0.0)
    background = gaussians.get_xyz.new_zeros(3)
    foreground, _, _ = mask_votes(camera, gaussians, pipeline, background, mask)
    weights = foreground.cpu().numpy()
    eligible = np.flatnonzero(weights > 0)
    if not len(eligible):
        raise ValueError("No Gaussians contributed to the masked pixels.")
    ranked = eligible[np.argsort(-weights[eligible])]
    limit = np.searchsorted(np.cumsum(weights[ranked], dtype=np.float64), weights.sum() * args.coverage) + 1
    original = ply["vertex"]
    children, replaced, painted = subdivide_vertices(original.data, ranked[:limit], record, mask.numpy(), source_rgb)
    keep = np.ones(original.count, dtype=bool)
    keep[replaced] = False
    vertex = PlyElement.describe(np.concatenate((original.data[keep], children)), "vertex", comments=original.comments)
    elements = [vertex if element.name == "vertex" else element for element in ply.elements]
    painted_ply = PlyData(elements, text=ply.text, byte_order=ply.byte_order, comments=ply.comments, obj_info=ply.obj_info)
    write_new_file(args.output, painted_ply.write)
    print(f"Replaced {len(replaced):,} Gaussians with {len(children):,} coplanar children, "
          f"including {painted:,} photo-colored children. Wrote {args.output}", flush=True)

    if args.preview is not None:
        with torch.no_grad():
            del painted_ply, vertex, elements, children, original, ply
            gaussians.load_ply(str(args.output))
            image = render(camera, gaussians, pipeline, background)["render"]
            rgb = (image.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        write_new_file(args.preview, lambda file: Image.fromarray(rgb).save(file, format="PNG"))
        print(f"Saved preview: {args.preview}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask", type=Path)
    parser.add_argument("-m", "--model-path", type=Path, required=True)
    parser.add_argument("--source-image", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--iteration", type=int)
    parser.add_argument("--image-name")
    parser.add_argument("--coverage", type=float, default=0.98,
                        help="Fraction of the original mask visibility to subdivide")
    args = parser.parse_args()
    if not 0 < args.coverage <= 1:
        parser.error("--coverage must be in (0, 1]")
    if args.output.suffix.lower() != ".ply" or (args.preview and args.preview.suffix.lower() != ".png"):
        parser.error("--output must end in .ply and --preview must end in .png")
    try:
        run(args)
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
