#!/usr/bin/env python3
"""
Live USB webcam → L-CNN TFLite on Raspberry Pi (UVC cameras, e.g. 1080p Jetaku-style).

The model still sees 32×32 RGB; full-HD frames are only captured then downscaled.

Install (keep NumPy 1.x for tflite-runtime; use older OpenCV — 4.13+ wants NumPy 2):

  pip install "numpy>=1.23,<2" tflite-runtime pillow
  pip install "opencv-python-headless>=4.8,<4.10"

**Live preview window:** `opencv-python-headless` has **no GUI** (`imshow` may fail).
  On a Pi **with desktop**, install the full wheel instead (same NumPy pin):

  pip uninstall -y opencv-python-headless
  pip install "opencv-python>=4.8,<4.10"

If OpenCV still pulls NumPy 2, pin explicitly, e.g. ``opencv-python==4.8.1.78``.

Usage:

  python3 pi_webcam_lcnn_tflite.py
  python3 pi_webcam_lcnn_tflite.py --device 0 --width 1920 --height 1080
  python3 pi_webcam_lcnn_tflite.py --width 640 --height 480   # faster on Pi

Quit: Q in the preview window, or Ctrl+C. Headless SSH: ``--no-window`` (default if no DISPLAY).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError as e:
    raise SystemExit(
        'Install OpenCV (see docstring): pip install "opencv-python-headless>=4.8,<4.10"'
    ) from e

from PIL import Image

from pi_run_lcnn_tflite import Interpreter, load_labels


def _has_gui_display() -> bool:
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _draw_overlay(
    bgr: np.ndarray,
    lines: list[str],
    model_rgb_32: np.ndarray | None,
) -> None:
    """Draw prediction text + optional 32×32 model input (upscaled) in the corner."""
    y = 28
    for line in lines[:5]:
        cv2.putText(
            bgr,
            line[:80],
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
            lineType=cv2.LINE_AA,
        )
        y += 22
    if model_rgb_32 is not None:
        # (32,32,3) float [0,1] → BGR for display
        u8 = (np.clip(model_rgb_32, 0.0, 1.0) * 255.0).astype(np.uint8)
        tiny_bgr = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
        zh, zw = 140, 140
        zoom = cv2.resize(tiny_bgr, (zw, zh), interpolation=cv2.INTER_NEAREST)
        h, w = bgr.shape[:2]
        y1, x1 = h - zh - 10, w - zw - 10
        bgr[y1 : y1 + zh, x1 : x1 + zw] = zoom
        cv2.putText(
            bgr,
            "32x32 to model",
            (x1, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            lineType=cv2.LINE_AA,
        )


def preprocess_rgb_uint8(rgb: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 RGB → (1,32,32,3) float32 [0,1]. Duplicated here so Pi works with older pi_run_lcnn_tflite.py."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected HxWx3 RGB image")
    try:
        resample = Image.Resampling.LANCZOS
    except AttributeError:
        resample = Image.LANCZOS
    img = Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8), mode="RGB")
    img = img.resize((32, 32), resample)
    x = np.asarray(img, dtype=np.float32) / 255.0
    return x[np.newaxis, ...]


def main() -> None:
    ap = argparse.ArgumentParser(description="Webcam stream + L-CNN TFLite")
    ap.add_argument("--model", type=Path, default=Path("lcnn_fruits360.tflite"))
    ap.add_argument("--labels", type=Path, default=Path("label_to_id.json"))
    ap.add_argument("--device", type=int, default=0, help="cv2.VideoCapture index (0 = first USB cam)")
    ap.add_argument("--width", type=int, default=1920, help="Capture width (e.g. 1920 for FHD)")
    ap.add_argument("--height", type=int, default=1080, help="Capture height (e.g. 1080 for FHD)")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument(
        "--interval",
        type=float,
        default=0.0,
        help="Minimum seconds between inferences (0 = every frame; use 0.2–0.5 on slow Pi)",
    )
    ap.add_argument(
        "--frames",
        type=int,
        default=0,
        help="Stop after this many inferences (0 = run until Ctrl+C)",
    )
    ap.add_argument(
        "--no-window",
        action="store_true",
        help="No live preview (for headless SSH). Default is to show a window if DISPLAY is set.",
    )
    args = ap.parse_args()

    use_window = not args.no_window and _has_gui_display()
    if not args.no_window and not _has_gui_display():
        print("No DISPLAY / WAYLAND_DISPLAY; running without preview. Use a desktop or SSH -X.", file=sys.stderr)

    id_to_label, _ = load_labels(args.labels)
    interpreter = Interpreter(model_path=str(args.model))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera --device {args.device}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera opened: requested {args.width}x{args.height}, actual ~{w}x{h}", flush=True)

    last_t = 0.0
    n_infer = 0
    overlay_lines: list[str] = ["Starting…"]
    last_model_view: np.ndarray | None = None

    gui_failed = False

    def show_frame(frame_bgr: np.ndarray) -> bool:
        """Returns False if user pressed q to quit."""
        nonlocal gui_failed
        if not use_window or gui_failed:
            return True
        disp = frame_bgr.copy()
        _draw_overlay(disp, overlay_lines, last_model_view)
        try:
            cv2.imshow("L-CNN webcam (q=quit)", disp)
        except cv2.error as e:
            print(
                "OpenCV has no GUI (common with opencv-python-headless). "
                "For a live window: pip uninstall opencv-python-headless && "
                'pip install "opencv-python>=4.8,<4.10"',
                file=sys.stderr,
            )
            print(e, file=sys.stderr)
            gui_failed = True
            return True
        return (cv2.waitKey(1) & 0xFF) != ord("q")

    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                print("Frame grab failed", file=sys.stderr)
                break

            now = time.monotonic()
            if args.interval > 0 and (now - last_t) < args.interval:
                if use_window and not show_frame(bgr):
                    break
                continue
            last_t = now

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            x = preprocess_rgb_uint8(rgb)
            last_model_view = x[0].copy()
            if inp["dtype"] != np.float32:
                raise SystemExit(f"Unexpected input dtype {inp['dtype']}")
            interpreter.set_tensor(inp["index"], x)
            interpreter.invoke()
            logits = interpreter.get_tensor(out["index"])[0]
            k = min(args.top, logits.shape[0])
            idx = np.argsort(logits)[-k:][::-1]

            overlay_lines = [time.strftime("%H:%M:%S")]
            for rank, i in enumerate(idx):
                overlay_lines.append(
                    f"{rank + 1}. {id_to_label[i]}  ({float(logits[i]):.3f})"
                )

            print(f"\n--- {overlay_lines[0]} ---")
            for line in overlay_lines[1:]:
                print(f"  {line}")
            sys.stdout.flush()

            n_infer += 1
            if args.frames and n_infer >= args.frames:
                if use_window:
                    show_frame(bgr)
                break

            if use_window and not show_frame(bgr):
                break
    finally:
        cap.release()
        if use_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
