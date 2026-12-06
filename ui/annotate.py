"""Frame composition and ROI overlays for the presenter console.

The browser is only a display surface: the Python worker reads the camera or
video, extracts the pulse, and streams an annotated JPEG.  These helpers keep
the visual language consistent across live, single-clip, and comparison modes.
"""

from __future__ import annotations

import cv2
import numpy as np

from rppg_core import (
    calculate_lower_cheek_boundary,
    create_forehead_roi_mask,
    create_left_cheek_roi_mask,
    create_right_cheek_roi_mask,
    eye_indices,
    face_oval_indices,
    forehead_boundaries,
    get_landmark_points,
    mouth_indices,
)

ROI_COLOR = (196, 244, 238)       # pale teal (BGR)
ROI_FILL = (96, 176, 166)         # muted teal
FACE_COLOR = (132, 224, 212)
DARK = (14, 18, 24)


def letterbox(
    frame_bgr: np.ndarray,
    target_w: int,
    target_h: int,
    fill: tuple[int, int, int] = DARK,
) -> tuple[np.ndarray, dict[str, float]]:
    """Resize with preserved aspect ratio and return the coordinate transform."""
    src_h, src_w = frame_bgr.shape[:2]
    if src_w <= 0 or src_h <= 0:
        raise ValueError("Frame has invalid dimensions")
    scale = min(target_w / float(src_w), target_h / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_h, target_w, 3), fill, dtype=np.uint8)
    ox = (target_w - new_w) // 2
    oy = (target_h - new_h) // 2
    canvas[oy:oy + new_h, ox:ox + new_w] = resized
    return canvas, {
        "scale": scale,
        "ox": float(ox),
        "oy": float(oy),
        "src_w": float(src_w),
        "src_h": float(src_h),
        "dst_w": float(new_w),
        "dst_h": float(new_h),
    }


def _scaled_contours(mask: np.ndarray, transform: dict[str, float]) -> list[np.ndarray]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scaled: list[np.ndarray] = []
    scale = transform["scale"]
    ox, oy = transform["ox"], transform["oy"]
    for contour in contours:
        pts = contour.astype(np.float64)
        pts[:, 0, 0] = pts[:, 0, 0] * scale + ox
        pts[:, 0, 1] = pts[:, 0, 1] * scale + oy
        scaled.append(pts.astype(np.int32))
    return scaled


def _draw_rois(
    canvas: np.ndarray,
    landmarks_norm: np.ndarray,
    transform: dict[str, float],
    *,
    alpha: float = 0.16,
) -> None:
    """Draw forehead and cheek masks plus the face oval on a letterboxed frame."""
    if landmarks_norm is None or len(landmarks_norm) <= max(face_oval_indices):
        return
    src_w = int(transform["src_w"])
    src_h = int(transform["src_h"])

    try:
        eye_pts = get_landmark_points(landmarks_norm, eye_indices, src_w, src_h)
        mouth_pts = get_landmark_points(landmarks_norm, mouth_indices, src_w, src_h)
        anchors_px = calculate_lower_cheek_boundary(eye_pts, mouth_pts)
    except (IndexError, ValueError):
        anchors_px = None

    masks: list[np.ndarray] = []
    if anchors_px is not None:
        for mask_fn, anchor in (
            (create_left_cheek_roi_mask, anchors_px[1]),
            (create_right_cheek_roi_mask, anchors_px[0]),
        ):
            try:
                masks.append(mask_fn(landmarks_norm, anchor, face_oval_indices, src_w, src_h))
            except (RuntimeError, ValueError, cv2.error):
                continue
    try:
        masks.append(create_forehead_roi_mask(landmarks_norm, forehead_boundaries, src_w, src_h))
    except (RuntimeError, ValueError, cv2.error):
        pass

    if masks:
        overlay = canvas.copy()
        for mask in masks:
            cv2.drawContours(overlay, _scaled_contours(mask, transform), -1, ROI_FILL, -1)
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, canvas)
        for mask in masks:
            cv2.drawContours(canvas, _scaled_contours(mask, transform), -1, ROI_COLOR, 1, cv2.LINE_AA)

    oval = np.column_stack([
        landmarks_norm[face_oval_indices, 0] * src_w * transform["scale"] + transform["ox"],
        landmarks_norm[face_oval_indices, 1] * src_h * transform["scale"] + transform["oy"],
    ]).astype(np.int32)
    cv2.polylines(canvas, [oval], isClosed=True, color=FACE_COLOR, thickness=1, lineType=cv2.LINE_AA)


def render_preview(
    frame_bgr: np.ndarray,
    landmarks_norm: np.ndarray | None,
    target_w: int,
    target_h: int,
    *,
    show_roi: bool = True,
) -> np.ndarray:
    """Letterbox one frame and draw the current ROI geometry."""
    canvas, transform = letterbox(frame_bgr, target_w, target_h)
    if show_roi and landmarks_norm is not None:
        _draw_rois(canvas, landmarks_norm, transform)
    return canvas


def compose_comparison(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    left_landmarks: np.ndarray | None,
    right_landmarks: np.ndarray | None,
    target_w: int,
    target_h: int,
    *,
    gap: int = 6,
) -> np.ndarray:
    """Render two synchronized clips side by side with a thin divider."""
    half_w = max(1, (target_w - gap) // 2)
    left = render_preview(left_bgr, left_landmarks, half_w, target_h)
    right = render_preview(right_bgr, right_landmarks, target_w - half_w - gap, target_h)
    canvas = np.full((target_h, target_w, 3), DARK, dtype=np.uint8)
    canvas[:, :half_w] = left
    canvas[:, half_w + gap:] = right
    cv2.line(canvas, (half_w + gap // 2, 0), (half_w + gap // 2, target_h), (52, 66, 82), 1)
    return canvas


def render_delta_heatmap(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    *,
    gain: float = 25.0,
) -> np.ndarray:
    """Visualize amplified pixel differences |right - left| * gain on a dark canvas.

    Untouched regions (eyes, eyebrows, mouth, background) stay dark while
    feathered skin modulation glows in bright emerald/teal.
    """
    if (
        left_bgr.ndim != 3
        or right_bgr.ndim != 3
        or left_bgr.shape != right_bgr.shape
        or left_bgr.shape[2] != 3
    ):
        raise ValueError(
            f"render_delta_heatmap requires matching 3-channel BGR frames "
            f"(got {left_bgr.shape} and {right_bgr.shape})"
        )
    diff = np.abs(right_bgr.astype(np.float32) - left_bgr.astype(np.float32))
    # Peak-preserving green-weighted magnitude with perceptual lift so 0.8-1.8 amp
    # modulation glows clearly under JPEG compression while zero-diff regions stay DARK.
    weighted = 0.25 * diff[:, :, 0] + 0.85 * diff[:, :, 1] + 0.20 * diff[:, :, 2]
    peak = np.max(diff, axis=2)
    mag = np.maximum(weighted, peak) * float(gain)
    norm = np.power(np.clip(mag / 255.0, 0.0, 1.0), 0.72)

    base = np.asarray(DARK, dtype=np.float32)
    glow = np.asarray((190.0, 248.0, 72.0), dtype=np.float32)  # BGR teal-emerald
    blended = base[None, None, :] + norm[:, :, None] * (glow - base)[None, None, :]
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def compose_delta_comparison(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    left_landmarks: np.ndarray | None,
    target_w: int,
    target_h: int,
    *,
    gain: float = 25.0,
    gap: int = 6,
) -> np.ndarray:
    """Render left video frame beside an amplified Delta heatmap of |right - left|."""
    half_w = max(1, (target_w - gap) // 2)
    right_w = target_w - half_w - gap
    left = render_preview(left_bgr, left_landmarks, half_w, target_h, show_roi=True)

    heatmap = render_delta_heatmap(left_bgr, right_bgr, gain=gain)
    right, transform = letterbox(heatmap, right_w, target_h)
    if left_landmarks is not None and len(left_landmarks) > max(face_oval_indices):
        src_w = int(transform["src_w"])
        src_h = int(transform["src_h"])
        oval = np.column_stack([
            left_landmarks[face_oval_indices, 0] * src_w * transform["scale"] + transform["ox"],
            left_landmarks[face_oval_indices, 1] * src_h * transform["scale"] + transform["oy"],
        ]).astype(np.int32)
        cv2.polylines(right, [oval], isClosed=True, color=(70, 120, 115), thickness=1, lineType=cv2.LINE_AA)

    canvas = np.full((target_h, target_w, 3), DARK, dtype=np.uint8)
    canvas[:, :half_w] = left
    canvas[:, half_w + gap:] = right
    cv2.line(canvas, (half_w + gap // 2, 0), (half_w + gap // 2, target_h), (52, 66, 82), 1)
    return canvas


def placeholder_frame(
    target_w: int,
    target_h: int,
    title: str = "CARDIOBREAK",
    subtitle: str = "WAITING FOR A LIVE SOURCE",
) -> np.ndarray:
    """A designed no-signal frame used before a camera or clip is selected."""
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    for y in range(target_h):
        ratio = y / max(target_h - 1, 1)
        canvas[y, :, :] = (
            int(14 + 10 * ratio),
            int(18 + 12 * ratio),
            int(24 + 14 * ratio),
        )

    step = 48
    grid = canvas.copy()
    for x in range(0, target_w, step):
        cv2.line(grid, (x, 0), (x, target_h), (34, 44, 56), 1)
    for y in range(0, target_h, step):
        cv2.line(grid, (0, y), (target_w, y), (34, 44, 56), 1)
    cv2.addWeighted(grid, 0.35, canvas, 0.65, 0, canvas)

    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(title, font, 1.15, 2)
    cv2.putText(
        canvas,
        title,
        ((target_w - tw) // 2, target_h // 2 - 8),
        font,
        1.15,
        (236, 241, 245),
        2,
        cv2.LINE_AA,
    )
    (sw, _), _ = cv2.getTextSize(subtitle, font, 0.48, 1)
    cv2.putText(
        canvas,
        subtitle,
        ((target_w - sw) // 2, target_h // 2 + th + 16),
        font,
        0.48,
        (126, 146, 166),
        1,
        cv2.LINE_AA,
    )

    pulse_y = target_h // 2 + 70
    xs = np.linspace(target_w * 0.3, target_w * 0.7, 160)
    wave = np.sin(np.linspace(0, 6 * np.pi, 160)) * 14
    pts = np.column_stack([xs, pulse_y + wave]).astype(np.int32)
    cv2.polylines(canvas, [pts], False, (150, 220, 208), 1, cv2.LINE_AA)
    return canvas
