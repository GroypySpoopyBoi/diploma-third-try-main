"""Main entry point for the SLAM application.

Usage:
    python -m src.main --gui                    # Launch with GUI
    python -m src.main --source video --video-path "video.mp4"   # CLI video
    python -m src.main --source camera --camera-index 0          # CLI camera
    python -m src.main --source dataset --dataset-path "seq_01"  # CLI dataset
"""

from __future__ import annotations

# MUST set these before importing numpy/scipy/opencv
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import atexit
import sys
import time
import traceback
from pathlib import Path

# Suppress Intel Fortran runtime messages
os.environ["FOR_DISABLE_CONSOLE_HANDLER"] = "1"

import argparse

import numpy as np

from src.config import SLAMConfig


def _cleanup() -> None:
    """Cleanup to prevent crashes on exit."""
    try:
        import gc
        gc.collect()
        import cv2
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        gc.collect()
    except Exception:
        pass


atexit.register(_cleanup)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monocular Visual Odometry & SLAM System")

    parser.add_argument("--gui", action="store_true", help="Launch GUI")
    parser.add_argument("--eval", action="store_true", help="Run evaluation mode")
    parser.add_argument(
        "--source", type=str, choices=["dataset", "video", "camera"],
        default="video", help="Video source type",
    )
    parser.add_argument("--dataset-path", type=str, default="", help="TUM dataset path")
    parser.add_argument("--video-path", type=str, default="", help="Video file path")
    parser.add_argument("--camera-index", type=int, default=0, help="Camera device index")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file path")
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU")
    parser.add_argument("--frame-skip", type=int, default=0, help="Skip N frames between processed frames (0=none)")
    parser.add_argument("--max-frames", type=int, default=0, help="Max frames to process (0=all)")
    parser.add_argument("--output-dir", type=str, default="output", help="Output directory")

    return parser.parse_args()


def run_gui(config: SLAMConfig) -> None:
    from PyQt6 import QtWidgets
    from src.gui.main_window import MainWindow

    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow(config)
    window.show()
    exit_code = app.exec()
    _cleanup()
    sys.exit(exit_code)


def _has_real_calibration(camera_model) -> bool:
    """Check if camera has real calibration (pcalib or vignette from dataset)."""
    if camera_model is None:
        return False
    return camera_model.pcalib is not None or camera_model.vignette is not None


def run_cli(config: SLAMConfig, args: argparse.Namespace) -> None:
    """Run SLAM in CLI mode — processes every frame sequentially."""
    from src.core.tracker import SLAMTracker
    from src.core.camera import CameraModel
    from src.data_io.video_source import create_video_source
    from src.slam_logging.runtime_logger import RuntimeLogger
    from src.slam_logging.slam_logger import SLAMLogger
    from src.data_io.trajectory_io import write_poses_matrix

    print("Starting SLAM in CLI mode...")
    print(f"  Source: {config.source.type}")

    # Initialize loggers
    runtime_logger = RuntimeLogger(
        log_dir=config.logging.log_dir,
        level=config.logging.level,
    )
    slam_logger = SLAMLogger(
        log_dir=config.logging.log_dir,
        level=config.logging.level,
        save_trajectory=config.logging.save_trajectory,
    )

    # Create video source
    print("Opening video source...")
    video_source = create_video_source(
        source_type=config.source.type,
        dataset_path=config.source.dataset_path,
        video_path=config.source.video_path,
        camera_index=config.source.camera_index,
        output_width=config.camera.width,
        output_height=config.camera.height,
    )

    # Create camera model from intrinsics
    K = video_source.get_camera_matrix(config.camera.width, config.camera.height)
    camera_model = None
    if K is not None:
        camera_model = CameraModel(
            fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2],
            k=config.camera.k,
            width=config.camera.width, height=config.camera.height,
        )

    # Create tracker
    print("Initializing tracker...")
    tracker = SLAMTracker(config, runtime_logger, slam_logger)
    if camera_model is not None:
        tracker.set_camera(camera_model)

    n_frames = len(video_source)
    print(f"Processing up to {n_frames} frames...")

    start_time = time.perf_counter()
    frame_skip = args.frame_skip if args.frame_skip > 0 else config.performance.frame_skip
    max_frames = args.max_frames
    last_image = None

    try:
        for frame_idx in range(n_frames):
            # Max frames limit
            if max_frames > 0 and frame_idx >= max_frames:
                print(f"  Reached max frames limit: {max_frames}")
                break

            # Progress report
            if frame_idx % 50 == 0:
                elapsed = time.perf_counter() - start_time
                fps = frame_idx / max(elapsed, 1e-6)
                print(f"  Frame {frame_idx}/{n_frames} ({fps:.1f} FPS)")

            image = video_source.get_frame(frame_idx)
            if image is None:
                print(f"  No frame at index {frame_idx}")
                break

            timestamp = video_source.get_timestamp(frame_idx)

            # Undistort only when real calibration is available
            if camera_model is not None and _has_real_calibration(camera_model):
                try:
                    image = camera_model.undistort_image(image, apply_photometric=True)
                except Exception as e:
                    print(f"  Undistort error: {e}")

            # Process frame — EVERY frame is processed (no skipping in tracker)
            try:
                result = tracker.process_frame(image, timestamp)
            except Exception as e:
                print(f"  Error at frame {frame_idx}: {e}")
                traceback.print_exc()
                continue

            # Status display
            if result.get("tracking"):
                status = "TRACKING"
            else:
                status = result.get("status", "UNKNOWN")

            if frame_idx % 50 == 0:
                print(f"  [{status}] inliers={result.get('inliers', 0)}, "
                      f"points={tracker.map_manager.n_points}, "
                      f"keyframes={tracker.map_manager.n_keyframes}")

            last_image = image.copy()

            # Skip frames in the VIDEO READING (not in tracking)
            # frame_skip=0 means process every frame
            # frame_skip=1 means process every 2nd frame
            if frame_skip > 0:
                # Advance the video source position without processing
                for _ in range(frame_skip):
                    skip_idx = frame_idx + 1
                    if skip_idx >= n_frames:
                        break
                    video_source.get_frame(skip_idx)  # just read, don't process

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"\nFatal error: {e}")
        traceback.print_exc()

    elapsed = time.perf_counter() - start_time
    print(f"\nCompleted in {elapsed:.2f}s")

    # Summary
    summary = tracker.get_summary()
    print(f"\n=== SLAM Summary ===")
    print(f"  Total frames processed: {summary['total_frames']}")
    print(f"  Tracking success rate:  {summary['success_rate']:.1%}")
    print(f"  Keyframes:              {summary['n_keyframes']}")
    print(f"  Map points:             {summary['n_map_points']}")
    print(f"  Average FPS:            {summary['current_fps']:.1f}")

    # Save trajectory
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trajectory = tracker.trajectory
    timestamps = np.array([i / 30.0 for i in range(len(trajectory))], dtype=np.float64)

    traj_path = output_dir / "trajectory.txt"
    write_poses_matrix(traj_path, timestamps, trajectory)
    print(f"\n  Trajectory saved to: {traj_path}")

    # Shutdown
    tracker.shutdown()
    video_source.close()


def run_evaluation(config: SLAMConfig, dataset_path: str) -> None:
    """Run evaluation on a dataset sequence."""
    from src.evaluation.evaluation import run_evaluation

    print(f"Running evaluation on: {dataset_path}")
    results = run_evaluation(config, dataset_path)

    print(f"\n=== Evaluation Results ===")
    if "ate" in results.get("metrics", {}):
        ate = results["metrics"]["ate"]
        print(f"  ATE RMSE:   {ate['ate_rmse']:.4f} m")
        print(f"  ATE Mean:   {ate['ate_mean']:.4f} m")
        print(f"  ATE Median: {ate['ate_median']:.4f} m")


def main() -> None:
    args = parse_args()

    # Load configuration
    config_path = Path(args.config)
    if config_path.exists():
        try:
            config = SLAMConfig.from_yaml(config_path)
            print(f"Loaded config from: {config_path}")
        except Exception as e:
            print(f"Warning: Config load failed ({e}), using defaults")
            config = SLAMConfig()
    else:
        config = SLAMConfig()

    # CLI overrides
    config.source.type = args.source
    if args.dataset_path:
        config.source.dataset_path = args.dataset_path
    if args.video_path:
        config.source.video_path = args.video_path
    config.source.camera_index = args.camera_index
    config.logging.level = args.log_level
    if args.no_gpu:
        config.features.use_gpu = False
        config.features.device = "cpu"
    config.output_dir = args.output_dir

    # Run
    if args.gui:
        run_gui(config)
    elif args.eval:
        if not config.source.dataset_path:
            print("Error: --dataset-path required for evaluation")
            sys.exit(1)
        run_evaluation(config, config.source.dataset_path)
    else:
        run_cli(config, args)


if __name__ == "__main__":
    main()
