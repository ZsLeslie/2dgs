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


def sample_grid(bounds, mask, origin=(0, 0)):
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
        mask_x, mask_y = x - origin[0], y - origin[1]
        xl, xr = np.clip(mask_x - 2 * step, 0, width), np.clip(mask_x + 3 * step, 0, width)
        yt, yb = np.clip(mask_y - 2 * step, 0, height), np.clip(mask_y + 3 * step, 0, height)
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


def parent_surfaces(vertices, parents, record):
    from scipy.special import expit
    from scipy.spatial.transform import Rotation

    camera_rotation = np.asarray(record["rotation"])
    camera_position = record["position"]
    centers = (np.column_stack([vertices[a][parents] for a in "xyz"]) - camera_position) @ camera_rotation
    rotations = np.column_stack([vertices[f"rot_{i}"][parents] for i in (1, 2, 3, 0)])
    frames = camera_rotation.T @ Rotation.from_quat(rotations).as_matrix()
    scales = np.exp(np.column_stack([vertices[f"scale_{i}"][parents] for i in range(2)]))
    alpha = expit(vertices["opacity"][parents])

    angles = np.arange(64) * (2 * np.pi / 64)
    circle = np.column_stack((np.cos(angles), np.sin(angles))) * 3.4
    perimeter = centers[:, None, :] + (circle[None] * scales[:, None]) @ frames[:, :, :2].transpose(0, 2, 1)
    return centers, frames, scales, alpha, perimeter


def projection_bounds(projected):
    return (*np.floor(projected.min(0)).astype(int), *np.ceil(projected.max(0) + 1).astype(int))


def sampling_grid(record, bounds, mask, origin=(0, 0)):
    focal = np.array([record["fx"], record["fy"]])
    principal = (np.array([record["width"], record["height"]]) - 1) / 2
    cells = sample_grid(bounds, mask, origin)
    centers_2d = cells[:, :2] + (cells[:, 2:3] - 1) / 2
    rays = np.column_stack(((centers_2d - principal) / focal, np.ones(len(cells))))
    px, py, step = cells.T
    x, y = px - origin[0], py - origin[1]
    inside = (step == 1) & (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    marked = np.zeros(len(cells), dtype=bool)
    marked[inside] = mask[y[inside], x[inside]]
    return cells, centers_2d, rays, marked


def build_children(vertex, record, surface, grid):
    from scipy.special import logit

    center, frame, scale, peak = surface
    cells, centers_2d, rays, marked = grid
    normal = frame[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = (center @ normal) / (rays @ normal)
        local = ((rays * depth[:, None] - center) @ frame[:, :2]) / scale
    parent_alpha = peak * np.exp(-0.5 * (local * local).sum(axis=1))
    keep = np.isfinite(parent_alpha) & (depth > 0.2) & (parent_alpha >= 1 / 255)
    if not (keep & marked).any():
        return None, None

    child = np.repeat(vertex, keep.sum())
    world_normal = np.broadcast_to(np.asarray(record["rotation"]) @ normal, (len(child), 3))
    xyz, child_scale, quat = projected_splats(record, *centers_2d[keep].T, depth[keep], world_normal, 0,
                                              min_view_cos=0)
    # Distribute a parent's optical thickness across the smaller kernels.
    sigma = 0.72 * cells[keep, 2]
    unit_mass = 1 / (2 * np.pi * 0.72 ** 2)
    child_alpha = -np.expm1(unit_mass * np.log1p(-np.minimum(parent_alpha[keep], 0.99)))
    for axis, values in zip("xyz", xyz.T):
        child[axis] = values
    for axis, values in enumerate(np.log(child_scale * sigma[:, None]).T):
        child[f"scale_{axis}"] = values
    for axis, values in enumerate(quat.T):
        child[f"rot_{axis}"] = values
    child["opacity"] = logit(child_alpha)
    return child, keep


def paint_children(children, indices, rgb):
    from utils.sh_utils import RGB2SH

    color = RGB2SH(rgb.astype(np.float32) / 255.0)
    for channel, values in enumerate(color.T):
        children[f"f_dc_{channel}"][indices] = values
    for field in children.dtype.names:
        if field.startswith("f_rest_"):
            children[field][indices] = 0


def subdivide_vertices(vertices, parents, record, mask, source_rgb):
    centers, frames, scales, alpha, perimeter = parent_surfaces(vertices, parents, record)
    # Preserve near-plane-crossing primitives instead of truncating their world-space support.
    safe = (perimeter[:, :, 2] > 0.2).all(axis=1)
    projected = project(record, perimeter[safe].reshape(-1, 3))
    if projected.size == 0:
        raise ValueError("No selected surfaces can be subdivided in this view.")
    bounds = projection_bounds(projected)
    left, top, right, bottom = bounds
    if (right - left) * (bottom - top) > 12 * mask.size:
        raise ValueError("Projected surface is too large to subdivide safely.")
    grid = sampling_grid(record, bounds, mask)
    cells, _, _, marked = grid

    children, replaced = [], []
    painted_count = 0
    for parent, center, frame, scale, peak, valid in zip(parents, centers, frames, scales, alpha, safe):
        if not valid:
            continue
        child, keep = build_children(vertices[parent:parent + 1], record, (center, frame, scale, peak), grid)
        if child is None:
            continue

        painted = marked[keep]
        px, py = cells[keep][painted, :2].T
        paint_children(child, painted, source_rgb[:, py, px].T)
        children.append(child)
        replaced.append(parent)
        painted_count += painted.sum()

    if not children:
        raise ValueError("The selected surfaces did not intersect the image mask.")
    return np.concatenate(children), np.asarray(replaced), painted_count


def intrinsics(record):
    return np.array([[record["fx"], 0, (record["width"] - 1) / 2],
                     [0, record["fy"], (record["height"] - 1) / 2],
                     [0, 0, 1]])


def warp_masks(observations, view_ids, reference, surface, bounds):
    import cv2

    center, frame, _, _ = surface
    normal = frame[:, 2]
    ref_rotation = np.asarray(reference["rotation"])
    ref_position = np.asarray(reference["position"])
    left, top, right, bottom = bounds
    width, height = right - left, bottom - top
    crop_to_pixels = np.array([[1, 0, left], [0, 1, top], [0, 0, 1]])
    crop_to_rays = np.linalg.solve(intrinsics(reference), crop_to_pixels)
    combined = np.zeros((height, width), dtype=np.uint8)
    for index in view_ids:
        record, mask, *_ = observations[index]
        inv_rotation = np.asarray(record["rotation"]).T
        rotation = inv_rotation @ ref_rotation
        translation = inv_rotation @ (ref_position - record["position"])
        # Restrict the camera-to-camera mapping to this parent's plane.
        plane_mapping = rotation + np.outer(translation, normal) / (center @ normal)
        transform = intrinsics(record) @ plane_mapping @ crop_to_rays
        warped = cv2.warpPerspective(mask, transform, (width, height),
                                     flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        combined |= warped
    return combined


def paint_from_views(children, fine_cells, observations, ranked_views):
    indices = np.flatnonzero(fine_cells)
    painted = np.zeros(len(children), dtype=bool)
    matched_views = set()
    points = np.column_stack([children[axis] for axis in "xyz"])
    for index in ranked_views:
        record, mask, image, *_ = observations[index]
        in_camera = (points[indices] - record["position"]) @ np.asarray(record["rotation"])
        front = in_camera[:, 2] > 0.2
        pixels = project(record, in_camera[front])
        x, y = np.floor(pixels + 0.5).astype(np.int64).T
        inside = (x >= 0) & (x < record["width"]) & (y >= 0) & (y < record["height"])
        x, y = x[inside], y[inside]
        marked = mask[y, x] != 0
        if marked.any():
            matched_views.add(index)
            selected = indices[front][inside][marked]
            unpainted = ~painted[selected]
            paint_children(children, selected[unpainted], image[:, y[marked][unpainted], x[marked][unpainted]].T)
            painted[selected] = True
    return painted.sum(), matched_views


def subdivide_parent_in_views(vertex, observations, views):
    anchors = []
    for index, _, surface, perimeter in views:
        if (perimeter[:, 2] <= 0.2).any() or abs(surface[0] @ surface[1][:, 2]) < 1e-8:
            continue
        record, mask, *_ = observations[index]
        bounds = projection_bounds(project(record, perimeter))
        area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])
        anchors.append((area, record, mask.size, surface, perimeter))

    anchors.sort(key=lambda anchor: -anchor[0])
    ranked_views = [index for index, *_ in views]
    best_child, best_count, best_views = None, 0, set()
    for zoom_x, zoom_y in ((1, 1), (2, 1), (1, 2), (2, 2), (4, 1), (1, 4), (4, 2), (2, 4), (4, 4)):
        for _, record, max_pixels, surface, perimeter in anchors:
            if (zoom_x, zoom_y) != (1, 1):
                # A finer reference prevents a narrow mark in another view from falling between samples.
                record = {**record, "width": record["width"] * zoom_x, "height": record["height"] * zoom_y,
                          "fx": record["fx"] * zoom_x, "fy": record["fy"] * zoom_y}
            bounds = projection_bounds(project(record, perimeter))
            width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
            if width * height > 12 * max_pixels or max(width, height) >= 32767:
                continue

            combined = warp_masks(observations, ranked_views, record, surface, bounds)
            grid = sampling_grid(record, bounds, combined, bounds[:2])
            child, keep = build_children(vertex, record, surface, grid)
            if child is None:
                continue

            count, matched = paint_from_views(child, grid[0][keep, 2] == 1, observations, ranked_views)
            if len(matched) == len(ranked_views):
                return child, count, matched
            if len(matched) > len(best_views):
                best_child, best_count, best_views = child, count, matched
    return best_child, best_count, best_views


def subdivide_multiview(vertices, observations):
    observations = [(record, mask.astype(np.uint8), image, parents, contributions)
                    for record, mask, image, parents, contributions in observations]
    parent_views = {}
    for index, (record, _, _, parents, contributions) in enumerate(observations):
        centers, frames, scales, alpha, perimeters = parent_surfaces(vertices, parents, record)
        for parent, weight, center, frame, scale, peak, perimeter in zip(
                parents, contributions, centers, frames, scales, alpha, perimeters):
            parent_views.setdefault(parent, []).append((index, weight, (center, frame, scale, peak), perimeter))

    children, replaced = [], []
    painted_count = 0
    matched_views = set()
    for parent in sorted(parent_views):
        views = sorted(parent_views[parent], key=lambda view: -view[1])
        child, painted, matched = subdivide_parent_in_views(vertices[parent:parent + 1], observations, views)
        if painted:
            children.append(child)
            replaced.append(parent)
            painted_count += painted
            matched_views.update(matched)

    if not children:
        raise ValueError("The selected surfaces did not intersect the image masks.")
    if len(matched_views) != len(observations):
        missing = [record["img_name"] for index, (record, *_) in enumerate(observations) if index not in matched_views]
        raise ValueError(f"No surfaces could be subdivided for the masks from {', '.join(missing)}.")
    return np.concatenate(children), np.asarray(replaced), painted_count


def run(args):
    checkpoint = find_checkpoint(args.model_path, args.iteration)
    for path in (args.output, args.preview):
        if path is not None and path.exists():
            raise FileExistsError(f"Output already exists: {path}")

    ply, gaussians, _ = load_gaussian_checkpoint(checkpoint)
    from gaussian_renderer import render
    from plyfile import PlyData, PlyElement

    pipeline = SimpleNamespace(compute_cov3D_python=False, depth_ratio=0.0)
    background = gaussians.get_xyz.new_zeros(3)
    pairs = [(mask, image, mask.stem) for mask, image in args.pair]
    if args.mask is not None:
        pairs.insert(0, (args.mask, args.source_image, args.image_name or args.mask.stem))
    observations = []
    for mask_path, image_path, camera_name in pairs:
        record = load_camera_record(args.model_path, camera_name)
        mask = read_mask(mask_path, record)
        source_rgb = read_source_rgb(image_path, record).numpy()
        camera = make_camera(record)
        foreground, _, _ = mask_votes(camera, gaussians, pipeline, background, mask)
        weights = foreground.cpu().numpy()
        eligible = np.flatnonzero(weights > 0)
        if not len(eligible):
            raise ValueError(f"No Gaussians contributed to masked pixels in {mask_path}.")
        ranked = eligible[np.argsort(-weights[eligible])]
        cumulative = np.cumsum(weights[ranked], dtype=np.float64)
        parents = ranked[:np.searchsorted(cumulative, weights.sum() * args.coverage) + 1]
        observations.append((record, mask.numpy(), source_rgb, parents, weights[parents]))
        print(f"Camera {record['img_name']}: {len(parents):,} candidate parents for {mask_path}", flush=True)

    original = ply["vertex"]
    if len(observations) == 1:
        record, mask, source_rgb, parents, _ = observations[0]
        children, replaced, painted = subdivide_vertices(original.data, parents, record, mask, source_rgb)
    else:
        children, replaced, painted = subdivide_multiview(original.data, observations)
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
            preview_camera = make_camera(observations[0][0])
            image = render(preview_camera, gaussians, pipeline, background)["render"]
            rgb = (image.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        write_new_file(args.preview, lambda file: Image.fromarray(rgb).save(file, format="PNG"))
        print(f"Saved preview: {args.preview}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask", nargs="?", type=Path, help="Mask for the original single-view invocation")
    parser.add_argument("-m", "--model-path", type=Path, required=True)
    parser.add_argument("--source-image", type=Path, help="Photo for the positional mask")
    parser.add_argument("--pair", nargs=2, action="append", type=Path, default=[], metavar=("MASK", "IMAGE"),
                        help="Add a mask and its photo. The mask stem identifies the camera. Repeat for more views.")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--preview", type=Path, help="Render from the positional mask's camera or the first --pair")
    parser.add_argument("--iteration", type=int)
    parser.add_argument("--image-name")
    parser.add_argument("--coverage", type=float, default=0.98,
                        help="Fraction of the original mask visibility to subdivide")
    args = parser.parse_args()
    if (args.mask is None) != (args.source_image is None):
        parser.error("the positional mask and --source-image must be supplied together")
    if args.mask is None and not args.pair:
        parser.error("provide a positional mask with --source-image, or one or more --pair MASK IMAGE arguments")
    if args.image_name and args.mask is None:
        parser.error("--image-name applies to the positional mask")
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
