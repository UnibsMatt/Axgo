"""Command line interface: ``vision-runtime predict <model> <image...>``."""
from __future__ import annotations

import argparse
import json
import sys

from vision_runtime import __version__
from vision_runtime.exceptions import VisionRuntimeError


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vision-runtime", description="Run Vision Platform exported models.")
    parser.add_argument("--version", action="version", version=f"vision-runtime {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    pred = sub.add_parser("predict", help="Predict one or more images")
    pred.add_argument("model", help="Export directory, manifest.json or .zip bundle")
    pred.add_argument("images", nargs="+", help="Image files")
    pred.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    pred.add_argument("--backend", default=None, help="onnxruntime | pytorch (default: from manifest)")
    pred.add_argument("--threshold", type=float, default=None, help="Override decision threshold")
    pred.add_argument("--json", action="store_true", help="Print JSON lines")
    pred.add_argument("--save-overlay", metavar="DIR", default=None,
                      help="Write visualization overlays into DIR")

    info = sub.add_parser("info", help="Print model metadata")
    info.add_argument("model")
    info.add_argument("--device", default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    from vision_runtime.model import VisionModel

    try:
        if args.command == "info":
            model = VisionModel.load(args.model, device=args.device)
            print(json.dumps(model.metadata, indent=2, default=str))
            return 0
        model = VisionModel.load(args.model, device=args.device, backend=args.backend)
        results = model.predict_batch(args.images, threshold=args.threshold)
        for path, result in zip(args.images, results):
            if args.json:
                print(json.dumps({"image": path, **result.to_dict()}, default=str))
            else:
                print(f"{path}: {result!r}")
            if args.save_overlay:
                _save_overlay(path, result, args.save_overlay)
    except VisionRuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _save_overlay(image_path: str, result, out_dir: str) -> None:
    from pathlib import Path

    from vision_runtime import visualization as viz
    from vision_runtime.results import AnomalyResult, ClassificationResult, SegmentationResult

    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    if isinstance(result, AnomalyResult):
        img = viz.overlay_anomaly(image_path, result)
    elif isinstance(result, SegmentationResult):
        img = viz.overlay_segmentation(image_path, result)
    elif isinstance(result, ClassificationResult):
        img = viz.draw_classification_label(image_path, result)
    else:
        return
    img.save(target / (Path(image_path).stem + "_overlay.png"))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
