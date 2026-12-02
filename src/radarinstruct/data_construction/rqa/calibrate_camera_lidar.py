"""Targetless IQ-1M camera/LiDAR calibration with disjoint stop validation.

Coordinates are explicit: p_camera = R_camera_from_os_sensor @ p_sensor + t.
The camera is the ORIGINAL distorted 1920x1080 OpenCV fisheye image. Ouster
range conversion includes beam offsets and lidar_to_sensor_transform once.
Only low-motion stops enter optimization; no raw dataset files are modified.
"""

import argparse
import hashlib
import html
import json
import lzma
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

R0 = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
INITIAL = np.array([0.0, 0.0, 0.0, 0.055, 0.0, -0.060])
SCALE = 0.5
WIDTH, HEIGHT = 960, 540
MIN_EDGE_SUPPORT = 120


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def nearest(t, value):
    j = int(np.searchsorted(t, value).clip(0, len(t) - 1))
    k = max(0, j - 1)
    return k if abs(t[k] - value) <= abs(t[j] - value) else j


def block(base, channel, index, dtype, shape):
    offsets = np.fromfile(base / (channel + "_i"), "<i8")
    with open(base / channel, "rb") as f:
        f.seek(int(offsets[index]))
        blob = f.read(int(offsets[index + 1] - offsets[index]))
    return np.frombuffer(lzma.decompress(blob), dtype).reshape(shape)


def ouster_xyz(ranges, meta):
    """Official Ouster lookup math; input staggered mm, output os_sensor m."""
    beam = meta["beam_intrinsics"]
    alt = np.deg2rad(beam["beam_altitude_angles"])[:, None]
    azoff = np.deg2rad(beam["beam_azimuth_angles"])[:, None]
    enc = 2 * np.pi * (1 - np.arange(ranges.shape[1]) / ranges.shape[1])[None, :]
    blt = np.array(beam["beam_to_lidar_transform"]).reshape(4, 4)
    bx, bz = blt[0, 3], blt[2, 3]
    r = ranges.astype(float) - np.hypot(bx, bz)
    az = enc - azoff
    xyz = (
        np.stack(
            [
                r * np.cos(alt) * np.cos(az) + bx * np.cos(enc),
                r * np.cos(alt) * np.sin(az) + bx * np.sin(enc),
                r * np.sin(alt) + bz,
            ],
            axis=-1,
        )
        * 0.001
    )
    lts = np.array(meta["lidar_intrinsics"]["lidar_to_sensor_transform"]).reshape(4, 4)
    xyz = xyz @ lts[:3, :3].T + lts[:3, 3] * 0.001
    xyz[ranges == 0] = 0
    return xyz


def destagger(a, meta):
    width = a.shape[1]
    shift = np.array(meta["lidar_data_format"]["pixel_shift_by_row"])
    cols = (np.arange(width)[None, :] - shift[:, None]) % width
    return a[np.arange(a.shape[0])[:, None], cols]


def transform(parameters):
    rotation = Rotation.from_rotvec(np.deg2rad(parameters[:3])).as_matrix() @ R0
    centre = parameters[3:6]
    return rotation, -rotation @ centre


PROJECTION_DOMAIN_POLICY = "opencv_fisheye_principal_branch_v1"


@lru_cache(maxsize=32)
def _fisheye_domain(k):
    if len(k) != 4 or not np.isfinite(k).all():
        raise ValueError("four finite fisheye coefficients required")
    # d(theta_d)/d(theta) = 1+3k1 theta^2+5k2 theta^4+7k3 theta^6+9k4 theta^8.
    roots = np.polynomial.polynomial.polyroots(
        [1.0, 3 * k[0], 5 * k[1], 7 * k[2], 9 * k[3]]
    )
    critical = [np.sqrt(r.real) for r in roots if abs(r.imag) < 1e-8 and r.real > 0]
    limit = float(min([np.pi / 2, *critical]))
    distorted = float(limit * (1 + sum(k[i] * limit ** (2 * i + 2) for i in range(4))))
    return limit, distorted


def fisheye_domain(intrinsics):
    limit, radius = _fisheye_domain(tuple(intrinsics["k"]))
    return {
        "policy": PROJECTION_DOMAIN_POLICY,
        "maximum_theta_rad": limit,
        "maximum_theta_deg": float(np.rad2deg(limit)),
        "maximum_distorted_radius": radius,
    }


def project(points, parameters, intrinsics, scale=SCALE, valid_branch_only=True):
    rotation, translation = transform(parameters)
    p = points @ rotation.T + translation
    radius = np.hypot(p[:, 0], p[:, 1])
    theta = np.arctan2(radius, p[:, 2])
    th2 = theta * theta
    k = intrinsics["k"]
    theta_d = theta * (1 + th2 * (k[0] + th2 * (k[1] + th2 * (k[2] + th2 * k[3]))))
    factor = theta_d / np.maximum(radius, 1e-10)
    uv = np.column_stack(
        [
            (intrinsics["fx"] * p[:, 0] * factor + intrinsics["cx"]) * scale,
            (intrinsics["fy"] * p[:, 1] * factor + intrinsics["cy"]) * scale,
        ]
    )
    if valid_branch_only:
        limit = _fisheye_domain(tuple(k))[0]
        valid = np.isfinite(p).all(1) & (p[:, 2] > 0) & (theta < limit - 1e-8)
        uv[~valid] = np.nan
    return uv, p[:, 2]


def motion_stops(sequence, max_speed=0.15, max_omega=0.02):
    with np.load(sequence / "_lidar/pose.npz") as z:
        ts = z["t"].copy()
        rotation = z["rot"]
        velocity = np.linalg.norm(z["vel"], axis=1)
        cos = (np.einsum("nij,nij->n", rotation[:-1], rotation[1:]) - 1) / 2
        omega = np.r_[
            np.arccos(cos.clip(-1, 1)) / np.maximum(np.diff(ts), 1e-8), np.inf
        ]
        raw_indices = np.flatnonzero(z["mask"])
        position = z["pos"].copy()
    valid = (velocity < max_speed) & (omega < max_omega)
    # A +/-0.3s margin addresses scan duration and moderate capture latency.
    ids = [
        i
        for i in np.flatnonzero(valid)
        if 4 <= i < len(ts) - 4 and valid[i - 3 : i + 4].all()
    ]
    groups = []
    for i in ids:
        if not groups or ts[i] - ts[groups[-1][-1]] > 1:
            groups.append([])
        groups[-1].append(i)
    stops = []
    for group in groups:
        best = min(group, key=lambda i: velocity[i] / max_speed + omega[i] / max_omega)
        if stops and np.linalg.norm(position[best] - stops[-1]["position_m"]) < 2:
            continue
        stops.append(
            {
                "lidar_index": int(raw_indices[best]),
                "lidar_time": float(ts[best]),
                "speed_mps": float(velocity[best]),
                "angular_speed_radps": float(omega[best]),
                "position_m": position[best].tolist(),
                "stationary_span_s": float(ts[group[-1]] - ts[group[0]]),
            }
        )
    return stops


def sample_points(
    good,
    intensity,
    geometric,
    *,
    max_intensity_points,
    max_geometry_points,
    max_cloud_points,
    seed,
):
    """Draw distinct indices within each feature pool and the visualization cloud."""
    rng = np.random.default_rng(seed)
    good = good.ravel()

    def sample(mask, limit):
        ids = np.flatnonzero(mask.ravel() & good)
        if len(ids) > limit:
            return rng.choice(ids, limit, replace=False)
        return ids

    intensity_ids = sample(intensity, max_intensity_points)
    geometry_ids = sample(geometric, max_geometry_points)
    selected = np.concatenate((intensity_ids, geometry_ids))
    labels = np.repeat(
        np.array([0, 1], dtype=np.uint8), [len(intensity_ids), len(geometry_ids)]
    )
    return selected, labels, sample(good, max_cloud_points)


def extract_frame(
    root,
    sequence,
    stop,
    intrinsics,
    cache,
    role,
    *,
    seed,
    max_intensity_points,
    max_geometry_points,
    max_cloud_points,
):
    base = root / sequence
    li = stop["lidar_index"]
    with np.load(base / "_camera/pose.npz") as z:
        ci0 = nearest(z["t"], stop["lidar_time"])
        ci = int(np.flatnonzero(z["mask"])[ci0])
        ct = float(z["t"][ci0])
    if abs(ct - stop["lidar_time"]) > 0.025:
        return None
    meta = json.loads((base / "lidar/lidar.json").read_text())
    shape = tuple(json.loads((base / "lidar/meta.json").read_text())["rng"]["shape"])
    ranges = block(base / "lidar", "rng", li, "<u2", shape)
    reflectance = block(base / "lidar", "rfl", li, "u1", shape)
    xyz = destagger(ouster_xyz(ranges, meta), meta)
    distance = np.linalg.norm(xyz, axis=-1)
    rng = destagger(ranges, meta).astype(float) * 0.001
    rfl = destagger(reflectance, meta)
    cap = cv2.VideoCapture(str(base / "_camera/video.avi"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ci)
    ok, rgb = cap.read()
    next_index = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
    cap.release()
    if not ok or next_index != ci + 1:
        raise ValueError(f"Camera frame read mismatch: {sequence}:{ci}")
    assert rgb.shape[:2] == (1080, 1920)
    image = cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    semantic = block(base / "_camera", "segment", ci, "u1", (160, 160))
    moving = cv2.resize(
        np.isin(semantic, [4, 7]).astype("uint8"),
        (WIDTH, HEIGHT),
        interpolation=cv2.INTER_NEAREST,
    )
    moving = cv2.dilate(moving, np.ones((25, 25), np.uint8)) > 0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.6)
    edges = cv2.Canny(gray, 45, 110, L2gradient=True)
    edges[moving] = 0
    dt = cv2.distanceTransform(255 - edges, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    geometric = np.zeros(shape, bool)
    # Keep the near side of horizontal depth discontinuities, not background.
    for shift in [-1, 1]:
        neighbour = np.roll(rng, shift, axis=1)
        geometric |= (neighbour - rng > np.maximum(0.30, 0.04 * rng)) & (neighbour > 0)
    # Compare adjacent azimuth samples WITHIN a beam. A 2D detector would
    # mistake beam-to-beam radiometric banding for physical image edges.
    filtered_rfl = cv2.GaussianBlur(rfl.astype("float32"), (5, 1), 0.8)
    horizontal_gradient = abs(
        np.roll(filtered_rfl, -1, axis=1) - np.roll(filtered_rfl, 1, axis=1)
    )
    contrast_threshold = np.maximum(7.0, 0.25 * filtered_rfl)
    intensity = horizontal_gradient > contrast_threshold
    intensity &= horizontal_gradient >= np.roll(horizontal_gradient, 1, axis=1)
    intensity &= horizontal_gradient > np.roll(horizontal_gradient, -1, axis=1)
    # Intensity edges must lie on locally continuous surfaces.
    stable = np.ones(shape, bool)
    for shift in [-1, 1]:
        stable &= abs(np.roll(rng, shift, axis=1) - rng) < np.maximum(0.15, 0.03 * rng)
    intensity &= stable
    intensity[[0, -1]] = False
    geometric[[0, -1]] = False
    good = (distance > 1.2) & (distance < 35) & (xyz[..., 0] > 0.4)
    points = xyz.reshape(-1, 3)
    uv, depth = project(points, INITIAL, intrinsics)
    inside = (
        (depth > 0.5)
        & (uv[:, 0] > 25)
        & (uv[:, 0] < WIDTH - 25)
        & (uv[:, 1] > 25)
        & (uv[:, 1] < HEIGHT - 25)
    )
    pixel = np.rint(uv).astype(int)
    static = np.zeros(len(points), bool)
    static[inside] = ~moving[pixel[inside, 1], pixel[inside, 0]]
    good = good.ravel() & inside & static
    selected, labels, cloud_ids = sample_points(
        good,
        intensity,
        geometric,
        seed=seed,
        max_intensity_points=max_intensity_points,
        max_geometry_points=max_geometry_points,
        max_cloud_points=max_cloud_points,
    )
    if len(selected) < MIN_EDGE_SUPPORT:
        return None
    frame_id = hashlib.sha256(f"{sequence}:{li}:{ci}".encode()).hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache / (frame_id + ".npz"),
        points=points[selected].astype("float32"),
        labels=labels,
        dt=dt,
        image=image,
        image_edges=edges,
        cloud=points[cloud_ids].astype("float32"),
        reflectance=rfl.ravel()[cloud_ids],
        point_reflectance=rfl.ravel()[selected],
    )
    return {
        **stop,
        "frame_id": frame_id,
        "sequence": sequence,
        "camera_index": ci,
        "camera_time": ct,
        "sync_gap_s": float(ct - stop["lidar_time"]),
        "role": role,
        "intensity_edge_points": int(np.count_nonzero(labels == 0)),
        "geometry_edge_points": int(np.count_nonzero(labels == 1)),
        "lidar_serial": meta["sensor_info"]["prod_sn"],
        "lidar_metadata_sha256": digest(base / "lidar/lidar.json"),
    }


def prepare(args):
    if args.max_intensity_points + args.max_geometry_points < MIN_EDGE_SUPPORT:
        raise ValueError(
            f"Combined edge sample capacity must support at least {MIN_EDGE_SUPPORT} points"
        )
    root, work = Path(args.root), Path(args.work)
    intrinsics = json.loads(Path(args.intrinsics).read_text())
    roles = json.loads(Path(args.sequences).read_text())
    frames = []
    for seq, role in roles.items():
        if role not in ["fit", "validation"]:
            raise ValueError(
                "Each sequence must be assigned exclusively to fit or validation"
            )
        stops = motion_stops(root / seq, args.max_speed, args.max_omega)
        if len(stops) > args.max_frames_per_sequence:
            ids = (
                np.linspace(0, len(stops) - 1, args.max_frames_per_sequence)
                .round()
                .astype(int)
            )
            stops = [stops[i] for i in ids]
        for stop in stops:
            frame = extract_frame(
                root,
                seq,
                stop,
                intrinsics,
                work / "frames",
                role,
                seed=args.seed + stop["lidar_index"],
                max_intensity_points=args.max_intensity_points,
                max_geometry_points=args.max_geometry_points,
                max_cloud_points=args.max_cloud_points,
            )
            if frame:
                frames.append(frame)
                print(
                    json.dumps(
                        {
                            "prepared": len(frames),
                            "sequence": seq,
                            "role": role,
                            "points": frame["intensity_edge_points"]
                            + frame["geometry_edge_points"],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        save_json(
            work / "manifest.json",
            {
                "frames": frames,
                "intrinsics": intrinsics,
                "image_scale": SCALE,
                "sampling": {
                    "seed": args.seed,
                    "max_frames_per_sequence": args.max_frames_per_sequence,
                    "max_intensity_points": args.max_intensity_points,
                    "max_geometry_points": args.max_geometry_points,
                    "max_cloud_points": args.max_cloud_points,
                },
                "root": str(root),
                "stationary_selection": {
                    "speed_max_mps": args.max_speed,
                    "angular_speed_max_radps": args.max_omega,
                    "minimum_motion_margin_s": 0.3,
                },
                "sequences": roles,
                "initial_parameters": INITIAL.tolist(),
            },
        )


def load_frames(work, role=None):
    manifest = json.loads((work / "manifest.json").read_text())
    frames = []
    for info in manifest["frames"]:
        if role is not None and info["role"] != role:
            continue
        with np.load(work / "frames" / (info["frame_id"] + ".npz")) as z:
            frames.append({**info, **{k: z[k].copy() for k in z.files}})
    return manifest, frames


def residuals(parameters, frames, intrinsics, priors=False):
    parts = []
    for f in frames:
        uv, depth = project(f["points"], parameters, intrinsics)
        values = map_coordinates(
            f["dt"],
            [uv[:, 1], uv[:, 0]],
            output=np.float64,
            order=1,
            mode="constant",
            cval=20,
        )
        values[depth < 0.3] = 20
        weights = np.where(f["labels"] == 0, 1.0, 0.6)
        parts.append(np.minimum(values, 20) * np.sqrt(weights * 2000 / len(values)))
    if priors:
        # Weak CAD-centre prior stabilizes near-unobservable translation only.
        parts.append((parameters[3:] - INITIAL[3:]) / 0.15)
    return np.concatenate(parts)


def metrics(parameters, frame, intrinsics):
    uv, depth = project(frame["points"], parameters, intrinsics)
    inside = (
        (depth > 0.3)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < WIDTH - 1)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < HEIGHT - 1)
    )
    values = (
        map_coordinates(
            frame["dt"],
            [uv[:, 1], uv[:, 0]],
            output=np.float64,
            order=1,
            mode="constant",
            cval=20,
        )
        / SCALE
    )
    values[~inside] = 40
    result = {"points": len(values), "in_image_fraction": float(inside.mean())}
    for label, name in [(0, "intensity"), (1, "geometry")]:
        v = values[frame["labels"] == label]
        if len(v):
            result[name] = {
                "count": len(v),
                "median_px": float(np.median(v)),
                "p90_px": float(np.quantile(v, 0.9)),
                "within_5px_fraction": float(np.mean(v <= 5)),
                "truncated_mean_px": float(np.minimum(v, 40).mean()),
            }
    return result


def overlay(frame, parameters, intrinsics, path):
    im = frame["image"].copy()
    uv, depth = project(frame["points"], parameters, intrinsics)
    for p, label, z in zip(uv, frame["labels"], depth):
        u, v = np.rint(p).astype(int)
        if z > 0.3 and 0 <= u < WIDTH and 0 <= v < HEIGHT:
            cv2.circle(
                im, (u, v), 1, (0, 255, 255) if label == 0 else (255, 0, 255), -1
            )
    cv2.imwrite(str(path), im)


def fit(args):
    work, out = Path(args.work), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    manifest, frames = load_frames(work, "fit")
    intr = manifest["intrinsics"]
    if len(frames) < 8:
        raise ValueError("At least 8 disjoint static fit frames required")
    lower = np.array([-8.0, -8.0, -8.0, -0.08, -0.15, -0.25])
    upper = np.array([8.0, 8.0, 8.0, 0.25, 0.15, 0.02])
    starts = [INITIAL.copy()]
    random = np.random.default_rng(args.seed)
    for _ in range(args.starts - 1):
        starts.append(
            INITIAL + np.r_[random.uniform(-3, 3, 3), random.uniform(-0.04, 0.04, 3)]
        )
    trials = []
    for index, start in enumerate(starts):
        start_time = time.time()
        solution = least_squares(
            residuals,
            start,
            args=(frames, intr, True),
            bounds=(lower, upper),
            loss="soft_l1",
            f_scale=2.0,
            x_scale=np.r_[np.ones(3), np.full(3, 0.05)],
            diff_step=1e-4,
            max_nfev=args.max_evaluations,
            ftol=1e-7,
            xtol=1e-7,
            gtol=1e-6,
        )
        item = {
            "start": start.tolist(),
            "parameters": solution.x.tolist(),
            "cost": float(solution.cost),
            "success": bool(solution.success),
            "nfev": solution.nfev,
            "optimality": float(solution.optimality),
        }
        trials.append(item)
        save_json(out / "fit_trials.json", trials)
        print(
            "FIT",
            index,
            json.dumps(item),
            "seconds",
            round(time.time() - start_time, 1),
            flush=True,
        )
    best = min(trials, key=lambda x: x["cost"])
    save_json(
        out / "fit_result.json",
        {
            "parameters": best["parameters"],
            "trials": trials,
            "intrinsics": intr,
            "fit_frames": [f["frame_id"] for f in frames],
            "manifest_sha256": digest(work / "manifest.json"),
            "seed": args.seed,
            "starts": args.starts,
            "transform_convention": "p_camera = R_camera_from_os_sensor @ p_os_sensor + t_m",
            "status": "candidate_pending_independent_validation",
        },
    )
    for f in frames[: args.preview_frames]:
        overlay(f, INITIAL, intr, out / (f["frame_id"] + "_initial.jpg"))
        overlay(
            f,
            np.array(best["parameters"]),
            intr,
            out / (f["frame_id"] + "_candidate.jpg"),
        )


def summarise_metric_rows(rows):
    result = {}
    for feature in ["intensity", "geometry"]:
        entries = [r[feature] for r in rows if feature in r]
        if entries:
            result[feature] = {
                "frames": len(entries),
                "edge_points": sum(e["count"] for e in entries),
                **{
                    k: float(np.mean([e[k] for e in entries]))
                    for k in [
                        "median_px",
                        "p90_px",
                        "within_5px_fraction",
                        "truncated_mean_px",
                    ]
                },
            }
    return result


def polyline_distances(points, polyline):
    """Distance to an explicitly identified image feature, never any RGB edge."""
    starts, ends = polyline[:-1], polyline[1:]
    vectors = ends - starts
    lengths_squared = np.einsum("ij,ij->i", vectors, vectors)
    if np.any(lengths_squared == 0):
        raise ValueError("Landmark polyline contains a zero-length segment")
    delta = points[:, None, :] - starts[None, :, :]
    along = np.einsum("nsi,si->ns", delta, vectors) / lengths_squared
    closest = starts[None, :, :] + along.clip(0, 1)[..., None] * vectors
    return np.linalg.norm(points[:, None, :] - closest, axis=-1).min(axis=1)


def validate_landmarks(args):
    """Supplementary, approximate visual correspondences; no parameter fitting.

    Ground-paint correspondences test a limited geometry/appearance scope.
    They do not replace the broad held-out check or establish absolute accuracy.
    The annotation includes explicit 3D points, so no temporary cache is needed.
    """
    annotation_path, calibration_path = Path(args.annotations), Path(args.calibration)
    annotations = json.loads(annotation_path.read_text())
    calibration = json.loads(calibration_path.read_text())
    params = np.r_[
        calibration["rotation_delta_from_nominal_rotvec_deg"],
        calibration["camera_centre_in_os_sensor_m"],
    ]
    intr = calibration["camera_intrinsics"]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows, pictures = [], {}
    for landmark in annotations["landmarks"]:
        points = np.array(landmark["points_os_sensor_m"], dtype=float)
        polyline = np.array(landmark["image_polyline_original_px"], dtype=float)
        if len(points) < 3 or len(polyline) < 2 or not np.isfinite(points).all():
            raise ValueError("Each landmark needs >=3 finite 3D points and a polyline")
        row = {
            k: landmark[k]
            for k in ["name", "frame_id", "sequence", "lidar_index", "camera_index"]
        }
        row["points"] = len(points)
        for name, parameters in [("initial", INITIAL), ("candidate", params)]:
            uv, depth = project(points, parameters, intr, scale=1.0)
            if np.any(depth <= 0.3):
                raise ValueError("A landmark projects behind the camera")
            distances = polyline_distances(uv, polyline)
            row[name] = {
                "median_px": float(np.median(distances)),
                "p90_px": float(np.quantile(distances, 0.9)),
                "within_8px_fraction": float(np.mean(distances <= 8)),
                "projected_original_px": uv.tolist(),
                "residuals_px": distances.tolist(),
            }
        rows.append(row)
        key = landmark["frame_id"]
        if key not in pictures:
            base = Path(args.root) / landmark["sequence"]
            cap = cv2.VideoCapture(str(base / "_camera/video.avi"))
            cap.set(cv2.CAP_PROP_POS_FRAMES, landmark["camera_index"])
            ok, rgb = cap.read()
            next_index = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
            cap.release()
            if not ok or next_index != landmark["camera_index"] + 1:
                raise ValueError("Landmark camera frame cannot be verified")
            pictures[key] = cv2.resize(
                rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA
            )
        im = pictures[key]
        cv2.polylines(
            im, [np.rint(polyline * SCALE).astype("int32")], False, (0, 255, 0), 1
        )
        for name, color in [("initial", (255, 100, 0)), ("candidate", (0, 0, 255))]:
            for pixel in np.array(row[name]["projected_original_px"]) * SCALE:
                cv2.circle(im, tuple(np.rint(pixel).astype(int)), 2, color, -1)
    summary = {}
    for name in ["initial", "candidate"]:
        summary[name] = {
            "mean_landmark_median_px": float(
                np.mean([r[name]["median_px"] for r in rows])
            ),
            "mean_landmark_within_8px_fraction": float(
                np.mean([r[name]["within_8px_fraction"] for r in rows])
            ),
        }
    result = {
        "status": "supplementary_approximate_road_paint_correspondence_check",
        "parameters_refitted": False,
        "landmarks": len(rows),
        "frames": len(pictures),
        "sequences": sorted({r["sequence"] for r in rows}),
        "points": sum(r["points"] for r in rows),
        "summary": summary,
        "per_landmark": rows,
        "annotation_method": annotations["annotation_method"],
        "limitations": [
            "Approximate visual polyline annotation; no surveyed calibration target.",
            "Ground paint only; cannot establish full 3D or indoor accuracy.",
            "These correspondences were identified with candidate overlays available; not a blind test.",
            "This supplemental result does not override the failed broad held-out edge check.",
        ],
        "provenance": {
            "annotations_sha256": digest(annotation_path),
            "calibration_file_sha256_at_evaluation": digest(calibration_path),
            "script_sha256": digest(__file__),
        },
    }
    save_json(out / "landmark_validation.json", result)
    for key, im in pictures.items():
        cv2.imwrite(
            str(out / (key + "_landmarks.jpg")), im, [cv2.IMWRITE_JPEG_QUALITY, 82]
        )
    print(
        "LANDMARK_VALIDATION",
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ["per_landmark", "provenance"]
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def validate(args):
    work, out = Path(args.work), Path(args.output)
    manifest, frames = load_frames(work)
    intr = manifest["intrinsics"]
    fit_result = json.loads((out / "fit_result.json").read_text())
    if "manifest_sha256" in fit_result and fit_result["manifest_sha256"] != digest(
        work / "manifest.json"
    ):
        raise ValueError(
            "The prepared frames changed after fitting. Fit again before validation."
        )
    params = np.array(fit_result["parameters"])
    fit_frames = [f for f in frames if f["role"] == "fit"]
    validation_frames = [f for f in frames if f["role"] == "validation"]
    fit_sequences = sorted({f["sequence"] for f in fit_frames})
    assert not set(fit_sequences) & {f["sequence"] for f in validation_frames}
    by_sequence = {}
    per_frame = []
    for f in frames:
        initial, candidate = metrics(INITIAL, f, intr), metrics(params, f, intr)
        row = {
            k: f[k]
            for k in [
                "frame_id",
                "sequence",
                "role",
                "lidar_index",
                "camera_index",
                "lidar_time",
                "camera_time",
                "sync_gap_s",
                "speed_mps",
                "angular_speed_radps",
            ]
        }
        row.update(initial=initial, candidate=candidate)
        per_frame.append(row)
        if f["role"] == "validation":
            overlay(f, INITIAL, intr, out / (f["frame_id"] + "_initial.jpg"))
            overlay(f, params, intr, out / (f["frame_id"] + "_candidate.jpg"))
    for seq in manifest["sequences"]:
        fs = [f for f in per_frame if f["sequence"] == seq]
        by_sequence[seq] = {
            "frames": len(fs),
            "role": manifest["sequences"][seq],
            "initial": summarise_metric_rows([f["initial"] for f in fs]),
            "candidate": summarise_metric_rows([f["candidate"] for f in fs]),
        }
    validation_summary = {
        "initial": summarise_metric_rows(
            [f["initial"] for f in per_frame if f["role"] == "validation"]
        ),
        "candidate": summarise_metric_rows(
            [f["candidate"] for f in per_frame if f["role"] == "validation"]
        ),
    }
    # Perturbed extrinsics test whether a dense image-edge field alone can
    # explain good scores. These controls are never used to fit parameters.
    controls = {}
    for axis in range(6):
        for sign in [-1, 1]:
            test = params.copy()
            test[axis] += sign * (2.0 if axis < 3 else 0.1)
            controls[f"axis_{axis}_{sign:+}"] = summarise_metric_rows(
                [metrics(test, f, intr) for f in validation_frames]
            )
    lower = np.array([-8.0, -8.0, -8.0, -0.08, -0.15, -0.25])
    upper = np.array([8.0, 8.0, 8.0, 0.25, 0.15, 0.02])
    jackknife = []
    for omit in fit_sequences:
        subset = [f for f in fit_frames if f["sequence"] != omit]
        solution = least_squares(
            residuals,
            params,
            args=(subset, intr, True),
            bounds=(lower, upper),
            loss="soft_l1",
            f_scale=2.0,
            x_scale=np.r_[np.ones(3), np.full(3, 0.05)],
            diff_step=1e-4,
            max_nfev=120,
            ftol=1e-7,
            xtol=1e-7,
            gtol=1e-6,
        )
        jackknife.append(
            {
                "omitted_sequence": omit,
                "parameters": solution.x.tolist(),
                "cost": float(solution.cost),
                "nfev": solution.nfev,
                "solver_success": bool(solution.success),
            }
        )
        print("JACKKNIFE", json.dumps(jackknife[-1]), flush=True)
    matrices = np.array([transform(np.array(x["parameters"]))[0] for x in jackknife])
    rotation, translation = transform(params)
    rotation_disagreement = [
        float(np.rad2deg(Rotation.from_matrix(r @ rotation.T).magnitude()))
        for r in matrices
    ]
    centres = np.array([x["parameters"][3:] for x in jackknife])
    translation_disagreement = np.linalg.norm(centres - params[3:], axis=1)
    empirical = {
        "method": "leave-one-fit-sequence-out; variation is not a metrological confidence interval",
        "rotation_disagreement_deg": rotation_disagreement,
        "camera_centre_disagreement_m": translation_disagreement.tolist(),
        "camera_centre_axis_range_m": np.ptp(centres, axis=0).tolist(),
        "results": jackknife,
    }
    t_camera_sensor = np.eye(4)
    t_camera_sensor[:3, :3], t_camera_sensor[:3, 3] = rotation, translation
    meta = json.loads(
        (Path(args.root) / frames[0]["sequence"] / "lidar/lidar.json").read_text()
    )
    t_sensor_lidar = np.array(
        meta["lidar_intrinsics"]["lidar_to_sensor_transform"], float
    ).reshape(4, 4)
    t_sensor_lidar[:3, 3] *= 0.001
    t_sensor_radar = np.eye(4)
    t_sensor_radar[:3, 3] = [0.060, 0, -0.132]
    assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-10)
    assert np.isclose(np.linalg.det(rotation), 1)
    assert np.allclose(
        t_camera_sensor @ np.linalg.inv(t_camera_sensor), np.eye(4), atol=1e-10
    )
    # Freeze explicit tests before claiming projection validation. This is
    # edge alignment, not ground-truth landmark reprojection precision.
    criteria = {
        "minimum_validation_frames": 10,
        "minimum_validation_sequences": 2,
        "mean_frame_intensity_median_px_max": 8.0,
        "mean_within_5px_fraction_min": 0.4,
        "mean_truncated_edge_cost_improvement_min": 0.05,
        "max_jackknife_rotation_disagreement_deg": 0.5,
        "max_jackknife_centre_disagreement_m": 0.05,
    }
    v0 = validation_summary["initial"]["intensity"]
    v1 = validation_summary["candidate"]["intensity"]
    improvement = 1 - v1["truncated_mean_px"] / v0["truncated_mean_px"]
    checks = {
        "validation_frame_count": len(validation_frames)
        >= criteria["minimum_validation_frames"],
        "validation_sequence_count": len({f["sequence"] for f in validation_frames})
        >= criteria["minimum_validation_sequences"],
        "edge_median": v1["median_px"]
        <= criteria["mean_frame_intensity_median_px_max"],
        "within_5px_fraction": v1["within_5px_fraction"]
        >= criteria["mean_within_5px_fraction_min"],
        "improvement": improvement
        >= criteria["mean_truncated_edge_cost_improvement_min"],
        "rotation_stability": max(rotation_disagreement)
        <= criteria["max_jackknife_rotation_disagreement_deg"],
        "translation_stability": float(max(translation_disagreement))
        <= criteria["max_jackknife_centre_disagreement_m"],
    }
    numerical_pass = all(checks.values())
    result = {
        "status": "estimated_with_stationary_projection_validation"
        if numerical_pass
        else "estimated_but_validation_incomplete",
        "numeric_projection_checks_passed": numerical_pass,
        "visual_review_status": "pending",
        "transform_convention": "p_camera_optical_m = R @ p_os_sensor_m + t_m",
        "camera_optical_axes": ["x image-right", "y image-down", "z forward"],
        "source_lidar_frame": "os_sensor (official Ouster lidar_to_sensor_transform already applied)",
        "T_camera_from_os_sensor": t_camera_sensor.tolist(),
        "T_os_sensor_from_camera": np.linalg.inv(t_camera_sensor).tolist(),
        "T_camera_from_os_lidar": (t_camera_sensor @ t_sensor_lidar).tolist(),
        "camera_centre_in_os_sensor_m": params[3:].tolist(),
        "rotation_delta_from_nominal_rotvec_deg": params[:3].tolist(),
        "T_camera_from_radar_nominal_mount": (
            t_camera_sensor @ t_sensor_radar
        ).tolist(),
        "radar_chain_assumptions": {
            "base_from_radar_translation_m": [0.060, 0, -0.110],
            "base_from_os_sensor_translation_m": [0, 0, 0.022],
            "radar_rotation_in_base": "URDF nominal identity",
        },
        "camera_intrinsics": intr,
        "camera_model": "OPENCV_FISHEYE",
        "original_image_size": [1920, 1080],
        "output_mask_transform": "stretch original distorted image to 160x160; do not undistort before this projection",
        "fit_frames": len(fit_frames),
        "validation_frames": len(validation_frames),
        "sequence_roles": manifest["sequences"],
        "validation_criteria": criteria,
        "validation_checks": checks,
        "validation": validation_summary,
        "edge_cost_improvement_fraction": improvement,
        "per_sequence": by_sequence,
        "empirical_stability": empirical,
        "perturbation_controls": controls,
        "limitations": [
            "No calibration target or independently measured 2D/3D landmark truth.",
            "Edge-to-nearest-RGB-edge residuals include cross-spectral texture differences; not ground-truth reprojection errors.",
            "Stationary/low-motion validation does not validate dynamic scan deskew or capture latency.",
            "Indoor sequence applicability requires separate checks; this fit uses outdoor stationary bike stops.",
            "Numeric RQA instance association and Doppler processing are separate downstream requirements.",
        ],
        "numeric_label_generation_enabled": False,
        "provenance": {
            "script_sha256": digest(__file__),
            "manifest_sha256": digest(work / "manifest.json"),
            "timestamp_basis": "dejittered lidar and camera timestamps in official pose.npz; raw indices via mask",
            "stationary_selection": manifest["stationary_selection"],
            "ouster_formula_reference": "RadarML/red-rover 668709464d68e12ce4b5cf890b28445059d89673 format/src/roverd/transforms/ouster.py",
            "fitting_feature": "per-beam horizontal reflectance gradients; foreground depth discontinuities",
            "matrix_translation_unit": "metre",
        },
    }
    save_json(out / "camera_lidar_extrinsics.json", result)
    save_json(
        out / "validation_frames.json", {"frames": per_frame, "manifest": manifest}
    )
    save_json(
        out / "perturbation_and_stability.json",
        {"controls": controls, "empirical": empirical},
    )
    cards = []
    for f in validation_frames:
        info = next(x for x in per_frame if x["frame_id"] == f["frame_id"])
        med = info["candidate"]["intensity"]["median_px"]
        cards.append(
            f"<article><h3>{html.escape(f['sequence'])} · LiDAR {f['lidar_index']} · RGB {f['camera_index']}</h3>"
            f"<p>最近可见光边缘距离中位数 {med:.2f} px；半尺寸图仅用于显示，统计换算到原图。</p>"
            f'<div class="pair"><figure><img src="{f["frame_id"]}_initial.jpg"><figcaption>机械初值</figcaption></figure>'
            f'<figure><img src="{f["frame_id"]}_candidate.jpg"><figcaption>估计外参</figcaption></figure></div></article>'
        )
    report = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>IQ-1M 相机—LiDAR 外参验证</title>
<style>body{{font:16px system-ui;margin:30px;max-width:1800px;background:#f5f7fa;color:#17212b}}article,section{{background:white;padding:20px;margin:20px 0;border-radius:10px}}.pair{{display:flex;gap:15px}}figure{{margin:0;width:50%}}img{{width:100%}}pre{{white-space:pre-wrap}}h1{{font-size:28px}}</style>
<h1>IQ-1M 相机—LiDAR 外参估计与验证</h1><section><p>拟合 {len(fit_frames)} 帧；独立序列验证 {len(validation_frames)} 帧。黄色点：同一激光束内的反射率方位边缘；紫色点：前景深度边缘。不同光谱的材质和纹理不保证所有边缘一一对应。</p>
<p>数值检查：{numerical_pass}；人工图像检查待记录。此处指标是边缘对齐残差，不能当作真实标定点重投影误差。低运动验证不包含动态目标时间标定。</p>
<pre>{html.escape(json.dumps({"T_camera_from_os_sensor": result["T_camera_from_os_sensor"], "validation": validation_summary, "checks": checks, "empirical_stability": {k: v for k, v in empirical.items() if k != "results"}}, ensure_ascii=False, indent=2))}</pre></section>{"".join(cards)}</html>"""
    (out / "calibration_review.html").write_text(report)
    print(
        "VALIDATION",
        json.dumps(
            {
                "status": result["status"],
                "validation": validation_summary,
                "checks": checks,
                "stability": {k: v for k, v in empirical.items() if k != "results"},
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def nonnegative_int(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return value


def main():
    cv2.setNumThreads(2)
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--root", required=True)
    a.add_argument("--intrinsics", required=True)
    a.add_argument("--sequences", required=True)
    a.add_argument("--work", required=True)
    a.add_argument("--max-speed", type=float, default=0.15)
    a.add_argument("--max-omega", type=float, default=0.02)
    a.add_argument(
        "--max-frames-per-sequence",
        type=positive_int,
        required=True,
        help="Maximum stationary frames to examine per sequence",
    )
    a.add_argument(
        "--max-intensity-points",
        type=positive_int,
        required=True,
        help="Maximum reflectance-edge points per frame",
    )
    a.add_argument(
        "--max-geometry-points",
        type=positive_int,
        required=True,
        help="Maximum depth-edge points per frame",
    )
    a.add_argument(
        "--max-cloud-points",
        type=positive_int,
        required=True,
        help="Maximum visualization cloud points per frame",
    )
    a.add_argument(
        "--seed",
        type=nonnegative_int,
        required=True,
        help="Base seed for point sampling",
    )
    a = sub.add_parser("fit")
    a.add_argument("--work", required=True)
    a.add_argument("--output", required=True)
    a.add_argument(
        "--starts", type=positive_int, required=True, help="Number of optimizer starts"
    )
    a.add_argument(
        "--seed",
        type=nonnegative_int,
        required=True,
        help="Seed for random optimizer starts",
    )
    a.add_argument(
        "--preview-frames",
        type=nonnegative_int,
        help="Maximum fit-frame previews (default: all)",
    )
    a.add_argument("--max-evaluations", type=int, default=120)
    a = sub.add_parser("validate")
    a.add_argument("--work", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--root", required=True)
    a = sub.add_parser("validate-landmarks")
    a.add_argument("--annotations", required=True)
    a.add_argument("--calibration", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--root", required=True)
    args = p.parse_args()
    {
        "prepare": prepare,
        "fit": fit,
        "validate": validate,
        "validate-landmarks": validate_landmarks,
    }[args.command](args)


if __name__ == "__main__":
    main()
