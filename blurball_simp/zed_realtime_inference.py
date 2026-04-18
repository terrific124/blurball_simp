from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path
from typing import Deque, Iterable, List, Optional

import cv2
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig
from PIL import Image

from dataloaders import build_img_transforms
from detectors import build_detector
from utils.image import get_affine_transform


def load_cfg(config_name: str, extra_overrides: Iterable[str]) -> DictConfig:
    config_dir = Path(__file__).resolve().parent / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name=config_name, overrides=list(extra_overrides))
    return cfg


def open_zed_camera(resolution_name: str, fps: int):
    try:
        from pyzed import sl  # type: ignore[reportMissingImports]
    except ImportError as exc:
        raise ImportError(
            "pyzed.sl is not available. Install the ZED SDK and Python bindings before running this script."
        ) from exc

    camera = sl.Camera()
    init_params = sl.InitParameters()
    init_params.depth_mode = sl.DEPTH_MODE.NONE
    init_params.coordinate_units = sl.UNIT.MILLIMETER
    init_params.camera_resolution = getattr(sl.RESOLUTION, resolution_name)
    init_params.camera_fps = fps

    status = camera.open(init_params)
    if status != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"Failed to open ZED camera: {status}")

    runtime_params = sl.RuntimeParameters()
    image = sl.Mat()
    return sl, camera, runtime_params, image


def grab_zed_frame(sl, camera, runtime_params, image) -> Optional[np.ndarray]:
    if camera.grab(runtime_params) != sl.ERROR_CODE.SUCCESS:
        return None

    camera.retrieve_image(image, sl.VIEW.LEFT, sl.MEM.CPU)
    frame = image.get_data()
    if frame is None:
        return None
    if frame.ndim == 3 and frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


def build_affine_mats(frame: np.ndarray, cfg: DictConfig, frames_in: int) -> torch.Tensor:
    height, width = frame.shape[:2]
    center = np.array([width / 2.0, height / 2.0], dtype=np.float32)
    scale = float(max(height, width))
    trans = np.stack(
        [
            get_affine_transform(
                center,
                scale,
                0,
                [cfg["model"]["inp_width"], cfg["model"]["inp_height"]],
                inv=1,
            )
            for _ in range(frames_in)
        ],
        axis=0,
    )
    return torch.tensor(trans, dtype=torch.float32)[None, :]


def preprocess_frame(frame: np.ndarray, transform) -> torch.Tensor:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    return transform(pil_img)


def select_best_detection(detections: List[dict]) -> Optional[dict]:
    if not detections:
        return None
    return max(detections, key=lambda det: det["score"])


def format_result(frame_index: int, detection: Optional[dict], elapsed_ms: float) -> str:
    if detection is None:
        return f"frame={frame_index:06d} visible=0 no_ball latency_ms={elapsed_ms:.1f}"

    xy = detection["xy"]
    return (
        f"frame={frame_index:06d} visible=1 "
        f"x={xy[0]:.1f} y={xy[1]:.1f} "
        f"length={detection['length']:.2f} angle={detection['angle']:.2f} "
        f"score={detection['score']:.4f} latency_ms={elapsed_ms:.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-time BlurBall inference from a ZED camera stream."
    )
    parser.add_argument(
        "--config-name",
        default="inference_blurball",
        help="Hydra config name under blurball_simp/configs.",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Path to a checkpoint file or a directory containing best_model.pth.tar.",
    )
    parser.add_argument(
        "--zed-resolution",
        default="HD720",
        help="ZED resolution enum name, for example HD720 or HD1080.",
    )
    parser.add_argument(
        "--zed-fps",
        type=int,
        default=30,
        help="ZED camera FPS.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the live ZED stream with OpenCV.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=-1,
        help="Stop after this many processed frames. Use -1 for infinite streaming.",
    )
    args, extra_overrides = parser.parse_known_args()

    if args.model_path is not None:
        extra_overrides.append(f"detector.model_path={args.model_path}")

    cfg = load_cfg(args.config_name, extra_overrides)
    if args.model_path is None and not cfg["detector"].get("model_path"):
        raise ValueError(
            "detector.model_path is required. Pass --model-path or set detector.model_path in overrides."
        )

    model_path = cfg["detector"]["model_path"]
    model_path_obj = Path(str(model_path))
    if model_path_obj.is_dir():
        candidate = model_path_obj / "best_model.pth.tar"
        if candidate.exists():
            cfg["detector"]["model_path"] = str(candidate)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the current BlurBall detector configuration.")

    detector = build_detector(cfg)
    _, transform = build_img_transforms(cfg)
    frames_in = cfg["model"]["frames_in"]
    frame_buffer: Deque[np.ndarray] = deque(maxlen=frames_in)

    sl, camera, runtime_params, image = open_zed_camera(args.zed_resolution, args.zed_fps)

    print("ZED stream opened. Press Ctrl+C to stop.")
    processed_frames = 0

    try:
        while True:
            frame = grab_zed_frame(sl, camera, runtime_params, image)
            if frame is None:
                continue

            frame_buffer.append(frame)
            if len(frame_buffer) < frames_in:
                continue

            latest_frame = frame_buffer[-1]
            affine_mats = build_affine_mats(latest_frame, cfg, frames_in)
            input_tensor = torch.cat(
                [preprocess_frame(buffer_frame, transform) for buffer_frame in frame_buffer],
                dim=0,
            ).unsqueeze(0)

            t_start = time.perf_counter()
            with torch.no_grad():
                batch_results, _ = detector.run_tensor(input_tensor, affine_mats)
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0

            detections = batch_results[0][frames_in - 1]
            best_detection = select_best_detection(detections)
            print(format_result(processed_frames, best_detection, elapsed_ms))

            if args.show:
                vis = latest_frame.copy()
                if best_detection is not None:
                    xy = best_detection["xy"]
                    center = (int(round(xy[0])), int(round(xy[1])))
                    cv2.circle(vis, center, 6, (0, 0, 255), 2)
                    text = (
                        f"x={xy[0]:.1f} y={xy[1]:.1f} "
                        f"l={best_detection['length']:.2f} a={best_detection['angle']:.2f}"
                    )
                    cv2.putText(
                        vis,
                        text,
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
                cv2.imshow("BlurBall ZED Realtime", vis)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

            processed_frames += 1
            if args.max_frames > 0 and processed_frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        camera.close()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()