"""Dataset CLI tool for inspecting and validating TUM sequences."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    """Dataset CLI entry point."""
    parser = argparse.ArgumentParser(description="TUM Dataset CLI Tool")
    subparsers = parser.add_subparsers(dest="command")

    # Info command
    info_parser = subparsers.add_parser("info", help="Show sequence info")
    info_parser.add_argument("sequence_path", type=str, help="Path to sequence folder")

    # Validate command
    validate_parser = subparsers.add_parser("validate", help="Validate sequence")
    validate_parser.add_argument("sequence_path", type=str, help="Path to sequence folder")

    # List sequences
    list_parser = subparsers.add_parser("list", help="List sequences in dataset root")
    list_parser.add_argument("dataset_root", type=str, help="Path to dataset root")

    args = parser.parse_args()

    if args.command == "info":
        _show_info(args.sequence_path)
    elif args.command == "validate":
        _validate(args.sequence_path)
    elif args.command == "list":
        _list_sequences(args.dataset_root)
    else:
        parser.print_help()


def _show_info(path: str) -> None:
    """Show sequence information."""
    from src.io.dataset import TUMSequence

    seq = TUMSequence(path)
    print(f"Sequence: {path}")
    print(f"  Frames: {len(seq)}")
    print(f"  Camera:")
    for k, v in seq.camera_params.items():
        print(f"    {k}: {v}")
    print(f"  Ground truth entries: {len(seq.groundtruth)}")
    print(f"  Has pcalib: {seq.pcalib is not None}")
    print(f"  Has vignette: {seq.vignette is not None}")


def _validate(path: str) -> None:
    """Validate sequence integrity."""
    from src.io.dataset import TUMSequence

    seq = TUMSequence(path)
    errors = []

    # Check required files
    required = ["camera.txt", "times.txt"]
    for f in required:
        if not (Path(path) / f).exists():
            errors.append(f"Missing: {f}")

    # Check frame count consistency
    n_frames = len(seq)
    n_times = len(seq._times)
    if n_frames != n_times:
        errors.append(f"Frame count mismatch: {n_frames} images vs {n_times} timestamps")

    # Check image loading
    if n_frames > 0:
        img = seq.get_frame(0)
        if img is None:
            errors.append("Failed to load first frame")
        else:
            print(f"  First frame shape: {img.shape}")

    if errors:
        print(f"Validation FAILED ({len(errors)} errors):")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    else:
        print("Validation PASSED")


def _list_sequences(root: str) -> None:
    """List all sequences in dataset root."""
    root_path = Path(root)
    sequences = sorted(root_path.glob("sequence_*"))

    print(f"Found {len(sequences)} sequences in {root}:")
    for seq_path in sequences:
        try:
            from src.io.dataset import TUMSequence
            seq = TUMSequence(seq_path)
            print(f"  {seq_path.name}: {len(seq)} frames, {len(seq.groundtruth)} GT poses")
        except Exception as e:
            print(f"  {seq_path.name}: ERROR - {e}")


if __name__ == "__main__":
    main()
