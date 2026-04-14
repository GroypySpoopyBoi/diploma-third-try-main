"""Full evaluation pipeline.

Runs SLAM on a sequence, computes metrics, and compares with baselines.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.config import SLAMConfig
from src.evaluation.metrics import EvaluationMetrics
from src.evaluation.baselines import BaselineLoader
from src.data_io.dataset import TUMSequence
from src.data_io.trajectory_io import write_tum_trajectory, write_poses_matrix


def run_evaluation(
    config: SLAMConfig,
    sequence_path: str,
    output_dir: str = "evaluation_results",
) -> dict:
    """Run full evaluation on a TUM sequence.

    Args:
        config: SLAM configuration
        sequence_path: Path to TUM sequence
        output_dir: Directory to save results

    Returns:
        Evaluation results dict
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load sequence
    print(f"Loading sequence: {sequence_path}")
    sequence = TUMSequence(sequence_path)
    n_frames = len(sequence)
    print(f"Sequence has {n_frames} frames")

    # Load ground truth
    gt_data = _extract_groundtruth(sequence)

    # Import and run SLAM
    from src.core.tracker import SLAMTracker
    from src.core.camera import CameraModel
    from src.logging.runtime_logger import RuntimeLogger
    from src.logging.slam_logger import SLAMLogger

    runtime_logger = RuntimeLogger(
        log_dir=str(output_path / "logs"),
        level=config.logging.level,
    )
    slam_logger = SLAMLogger(
        log_dir=str(output_path / "logs"),
        level=config.logging.level,
        save_trajectory=config.logging.save_trajectory,
    )

    tracker = SLAMTracker(config, runtime_logger, slam_logger)

    # Set camera
    camera = CameraModel.from_tum_sequence(
        sequence, config.camera.width, config.camera.height,
    )
    tracker.set_camera(camera)

    # Process all frames
    print("Processing frames...")
    start_time = time.perf_counter()

    frame_skip = config.performance.frame_skip
    for frame_idx in range(n_frames):
        if frame_idx % 100 == 0:
            print(f"  Frame {frame_idx}/{n_frames}")

        image = sequence.get_frame(frame_idx)
        if image is None:
            continue

        timestamp = sequence.get_timestamp(frame_idx)

        # Undistort
        image = camera.undistort_image(image, apply_photometric=True)

        result = tracker.process_frame(image, timestamp)

    elapsed = time.perf_counter() - start_time
    print(f"Processing completed in {elapsed:.2f}s")

    # Get results
    trajectory = tracker.trajectory
    slam_summary = tracker.get_summary()

    # Save trajectory
    est_timestamps = np.array(tracker._timestamps, dtype=np.float64)
    est_positions = np.array([T[:3, 3] for T in trajectory], dtype=np.float64)

    traj_path = output_path / "estimated_trajectory.txt"
    write_poses_matrix(traj_path, est_timestamps, trajectory)
    print(f"Trajectory saved to: {traj_path}")

    # Compute metrics
    metrics = {}

    if gt_data is not None and "ate" in config.evaluation.metrics:
        gt_ts = gt_data["timestamps"]
        gt_pos = gt_data["positions"]

        ate = EvaluationMetrics.compute_ate(
            est_timestamps, est_positions, gt_ts, gt_pos,
        )
        metrics["ate"] = ate
        print(f"\nATE RMSE: {ate['ate_rmse']:.4f} m")

    if gt_data is not None and "rpe" in config.evaluation.metrics:
        gt_poses = _build_gt_poses(gt_data)
        rpe = EvaluationMetrics.compute_rpe(trajectory, gt_poses)
        metrics["rpe"] = rpe
        print(f"RPE Translation: {rpe['rpe_trans_mean']:.4f} m")
        print(f"RPE Rotation: {rpe['rpe_rotation_mean']:.4f} deg")

    if gt_data is not None and "drift" in config.evaluation.metrics:
        drift = EvaluationMetrics.compute_drift(est_positions, gt_data["positions"])
        metrics["drift"] = drift
        print(f"Drift: {drift:.2f}%")

    # Compare with baselines
    baselines_comparison = {}
    if config.evaluation.compare_baselines:
        print("\nLoading baselines for comparison...")
        baseline_loader = BaselineLoader(config.evaluation.baseline_dir)

        seq_name = Path(sequence_path).name

        # Load ORB-SLAM (option 0, default)
        orb_result = baseline_loader.load_orb_slam_result(seq_name, option=0)
        if orb_result is not None:
            orb_ts, orb_pos, _ = orb_result
            orb_ate = EvaluationMetrics.compute_ate(
                orb_ts, orb_pos, gt_data["timestamps"], gt_data["positions"],
            )
            baselines_comparison["orb_slam"] = orb_ate
            print(f"ORB-SLAM3 ATE: {orb_ate['ate_rmse']:.4f} m")

        # Load DSO (option 0, default)
        dso_result = baseline_loader.load_dso_result(seq_name, option=0)
        if dso_result is not None:
            dso_ts, dso_pos, _ = dso_result
            dso_ate = EvaluationMetrics.compute_ate(
                dso_ts, dso_pos, gt_data["timestamps"], gt_data["positions"],
            )
            baselines_comparison["dso"] = dso_ate
            print(f"DSO ATE: {dso_ate['ate_rmse']:.4f} m")

    # Save results
    results = {
        "sequence": sequence_path,
        "timestamp": datetime.now().isoformat(),
        "processing_time_s": elapsed,
        "n_frames": n_frames,
        "summary": slam_summary,
        "metrics": metrics,
        "baselines_comparison": baselines_comparison,
    }

    results_path = output_path / "evaluation_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {results_path}")

    # Shutdown
    tracker.shutdown()

    return results


def _extract_groundtruth(sequence):
    """Extract ground truth from sequence."""
    gt = sequence.groundtruth
    if not gt:
        return None

    timestamps = []
    positions = []
    orientations = []

    for ts, (pos, quat) in sorted(gt.items()):
        timestamps.append(ts)
        positions.append(pos)
        orientations.append(quat)

    return {
        "timestamps": np.array(timestamps, dtype=np.float64),
        "positions": np.array(positions, dtype=np.float64),
        "orientations": np.array(orientations, dtype=np.float64),
    }


def _build_gt_poses(gt_data):
    """Build 4x4 ground truth poses from position and orientation data."""
    from utils.geometry import pose_to_matrix
    poses = []
    for i in range(len(gt_data["positions"])):
        pos = gt_data["positions"][i]
        quat = gt_data["orientations"][i]
        poses.append(pose_to_matrix(pos, quat))
    return poses
