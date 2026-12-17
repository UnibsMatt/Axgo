"""Model manifest parsing and validation.

Validation is implemented manually (mirroring ``schemas/model-manifest.schema.json``) so the runtime
needs no extra dependency. If ``jsonschema`` is installed, the bundled JSON schema is applied as well.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from vision_runtime.exceptions import ManifestError

SUPPORTED_MAJOR = 1
TASKS = ("classification", "anomaly", "segmentation")
EXPORT_FORMATS = ("onnx", "torchscript", "pytorch_state_dict")
DTYPES = ("float32", "float16", "uint8")
LAYOUTS = ("NCHW", "NHWC")
COLOR_SPACES = ("RGB", "BGR", "GRAY")
RESIZE_MODES = ("stretch", "letterbox", "center_crop")
INTERPOLATIONS = ("bilinear", "nearest", "bicubic")
OUTPUT_KINDS = (
    "logits", "probabilities", "anomaly_score", "anomaly_map", "anomaly_label", "anomaly_mask",
    "segmentation_logits", "segmentation_mask", "features", "other",
)
POSTPROCESSING_TYPES = ("softmax", "sigmoid", "identity", "anomaly", "segmentation_argmax", "segmentation_sigmoid")
RUNTIME_BACKENDS = ("onnxruntime", "pytorch")
TOP_LEVEL_KEYS = {
    "manifest_version", "model_id", "model_version", "name", "task", "framework", "architecture", "export_format",
    "model_file", "created_at", "input", "preprocessing", "outputs", "postprocessing", "classes", "runtime",
    "training", "metrics", "extra",
}
REQUIRED_KEYS = (
    "manifest_version", "model_id", "model_version", "task", "framework", "architecture", "export_format",
    "model_file", "input", "preprocessing", "outputs", "postprocessing", "runtime",
)


@dataclass(frozen=True)
class InputSpec:
    name: str
    shape: tuple[int | str, ...]
    dtype: str = "float32"
    layout: str = "NCHW"
    color_space: str = "RGB"
    dynamic_batch: bool = False

    @property
    def channels(self) -> int:
        dim = self.shape[1] if self.layout == "NCHW" else self.shape[3]
        if isinstance(dim, int):
            return dim
        return 1 if self.color_space == "GRAY" else 3

    @property
    def batch_size(self) -> int | None:
        """Fixed batch size, or None when the batch dimension is dynamic."""
        first = self.shape[0]
        if self.dynamic_batch or not isinstance(first, int):
            return None
        return first


@dataclass(frozen=True)
class PreprocessingSpec:
    resize: tuple[int, int]  # (height, width)
    resize_mode: str = "stretch"
    interpolation: str = "bilinear"
    scale: float = 1.0 / 255.0
    normalization: dict[str, list[float]] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OutputSpec:
    name: str
    kind: str
    shape: tuple[int | str, ...] | None = None
    description: str = ""


@dataclass(frozen=True)
class PostprocessingSpec:
    type: str
    threshold: float | None = None
    top_k: int | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RuntimeSpec:
    backend: str
    opset: int | None = None
    min_runtime_version: str | None = None
    requires: tuple[str, ...] = ()


@dataclass(frozen=True)
class Manifest:
    manifest_version: str
    model_id: str
    model_version: str
    task: str
    framework: str
    architecture: str
    export_format: str
    model_file: str
    input: InputSpec
    preprocessing: PreprocessingSpec
    outputs: tuple[OutputSpec, ...]
    postprocessing: PostprocessingSpec
    runtime: RuntimeSpec
    classes: tuple[str, ...] = ()
    name: str | None = None
    created_at: str | None = None
    training: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def output_by_kind(self, *kinds: str) -> OutputSpec | None:
        for kind in kinds:
            for out in self.outputs:
                if out.kind == kind:
                    return out
        return None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.raw)


# ---------------------------------------------------------------------------------------------
def _err(errors: list[str], path: str, message: str) -> None:
    errors.append(f"{path}: {message}")


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_enum(errors: list[str], path: str, value: Any, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        _err(errors, path, f"must be one of {list(allowed)}, got {value!r}")


def _check_str(errors: list[str], path: str, value: Any) -> None:
    if not isinstance(value, str) or not value:
        _err(errors, path, "must be a non-empty string")


def validate_manifest_dict(data: Any) -> list[str]:
    """Return a list of human-readable validation errors (empty if valid)."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["manifest: must be a JSON object"]

    version = data.get("manifest_version")
    if isinstance(version, str):
        major = version.split(".", 1)[0]
        if not major.isdigit():
            _err(errors, "manifest_version", f"invalid version {version!r}")
        elif int(major) != SUPPORTED_MAJOR:
            # Reported separately with a dedicated message by parse_manifest.
            _err(errors, "manifest_version", f"unsupported major version {version!r} (supported: {SUPPORTED_MAJOR}.x)")
    for key in REQUIRED_KEYS:
        if key not in data:
            _err(errors, key, "is required")
    for key in data:
        if key not in TOP_LEVEL_KEYS:
            _err(errors, key, "unknown property")

    for key in ("manifest_version", "model_id", "model_version", "framework", "architecture", "model_file"):
        if key in data:
            _check_str(errors, key, data[key])
    if "task" in data:
        _check_enum(errors, "task", data["task"], TASKS)
    if "export_format" in data:
        _check_enum(errors, "export_format", data["export_format"], EXPORT_FORMATS)

    inp = data.get("input")
    if inp is not None:
        if not isinstance(inp, dict):
            _err(errors, "input", "must be an object")
        else:
            for key in ("name", "shape", "dtype", "color_space"):
                if key not in inp:
                    _err(errors, f"input.{key}", "is required")
            extra_keys = set(inp) - {"name", "shape", "dtype", "layout", "color_space", "dynamic_batch"}
            for key in extra_keys:
                _err(errors, f"input.{key}", "unknown property")
            shape = inp.get("shape")
            if shape is not None:
                if not isinstance(shape, list) or len(shape) != 4:
                    _err(errors, "input.shape", "must be a list of 4 dimensions")
                else:
                    for i, dim in enumerate(shape):
                        if not ((_is_int(dim) and dim >= 1) or isinstance(dim, str)):
                            _err(errors, f"input.shape[{i}]", "must be a positive integer or a symbolic string")
            if "dtype" in inp:
                _check_enum(errors, "input.dtype", inp["dtype"], DTYPES)
            if "layout" in inp:
                _check_enum(errors, "input.layout", inp["layout"], LAYOUTS)
            if "color_space" in inp:
                _check_enum(errors, "input.color_space", inp["color_space"], COLOR_SPACES)
            if "dynamic_batch" in inp and not isinstance(inp["dynamic_batch"], bool):
                _err(errors, "input.dynamic_batch", "must be a boolean")

    pre = data.get("preprocessing")
    if pre is not None:
        if not isinstance(pre, dict):
            _err(errors, "preprocessing", "must be an object")
        else:
            resize = pre.get("resize")
            if resize is None:
                _err(errors, "preprocessing.resize", "is required")
            elif not (isinstance(resize, list) and len(resize) == 2 and all(_is_int(v) and v >= 1 for v in resize)):
                _err(errors, "preprocessing.resize", "must be [height, width] positive integers")
            if "resize_mode" in pre:
                _check_enum(errors, "preprocessing.resize_mode", pre["resize_mode"], RESIZE_MODES)
            if "interpolation" in pre:
                _check_enum(errors, "preprocessing.interpolation", pre["interpolation"], INTERPOLATIONS)
            if "scale" in pre and not _is_num(pre["scale"]):
                _err(errors, "preprocessing.scale", "must be a number")
            norm = pre.get("normalization")
            if norm is not None:
                if not isinstance(norm, dict):
                    _err(errors, "preprocessing.normalization", "must be null or an object")
                else:
                    for key in ("mean", "std"):
                        vals = norm.get(key)
                        if not (isinstance(vals, list) and 1 <= len(vals) <= 3 and all(_is_num(v) for v in vals)):
                            _err(errors, f"preprocessing.normalization.{key}", "must be a list of 1-3 numbers")
                    std = norm.get("std")
                    if isinstance(std, list) and any(_is_num(v) and v <= 0 for v in std):
                        _err(errors, "preprocessing.normalization.std", "values must be > 0")
                    for key in set(norm) - {"mean", "std"}:
                        _err(errors, f"preprocessing.normalization.{key}", "unknown property")

    outputs = data.get("outputs")
    if outputs is not None:
        if not isinstance(outputs, list) or not outputs:
            _err(errors, "outputs", "must be a non-empty list")
        else:
            for i, out in enumerate(outputs):
                if not isinstance(out, dict):
                    _err(errors, f"outputs[{i}]", "must be an object")
                    continue
                if "name" not in out or not isinstance(out.get("name"), str):
                    _err(errors, f"outputs[{i}].name", "is required (string)")
                if "kind" not in out:
                    _err(errors, f"outputs[{i}].kind", "is required")
                else:
                    _check_enum(errors, f"outputs[{i}].kind", out["kind"], OUTPUT_KINDS)
                for key in set(out) - {"name", "kind", "shape", "description"}:
                    _err(errors, f"outputs[{i}].{key}", "unknown property")

    post = data.get("postprocessing")
    if post is not None:
        if not isinstance(post, dict):
            _err(errors, "postprocessing", "must be an object")
        else:
            if "type" not in post:
                _err(errors, "postprocessing.type", "is required")
            else:
                _check_enum(errors, "postprocessing.type", post["type"], POSTPROCESSING_TYPES)
            thr = post.get("threshold")
            if thr is not None and not _is_num(thr):
                _err(errors, "postprocessing.threshold", "must be a number or null")
            if "top_k" in post and not (_is_int(post["top_k"]) and post["top_k"] >= 1):
                _err(errors, "postprocessing.top_k", "must be a positive integer")
            if "params" in post and not isinstance(post["params"], dict):
                _err(errors, "postprocessing.params", "must be an object")

    classes = data.get("classes")
    if classes is not None and not (isinstance(classes, list) and all(isinstance(c, str) for c in classes)):
        _err(errors, "classes", "must be a list of strings")

    rt = data.get("runtime")
    if rt is not None:
        if not isinstance(rt, dict):
            _err(errors, "runtime", "must be an object")
        elif "backend" not in rt:
            _err(errors, "runtime.backend", "is required")
        else:
            _check_enum(errors, "runtime.backend", rt["backend"], RUNTIME_BACKENDS)

    for key in ("training", "metrics", "extra"):
        if key in data and not isinstance(data[key], dict):
            _err(errors, key, "must be an object")
    return errors


def bundled_schema() -> dict[str, Any]:
    text = resources.files("vision_runtime").joinpath("schemas/model-manifest.schema.json").read_text("utf-8")
    return json.loads(text)


def _jsonschema_errors(data: dict[str, Any]) -> list[str]:
    try:
        import jsonschema
    except ImportError:
        return []
    validator = jsonschema.Draft202012Validator(bundled_schema())
    return [
        f"{'.'.join(str(p) for p in err.absolute_path) or 'manifest'}: {err.message}"
        for err in sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path))
    ]


def parse_manifest(data: dict[str, Any], *, strict_schema: bool = True) -> Manifest:
    """Validate and convert a manifest dict. Raises ManifestError listing every problem."""
    version = data.get("manifest_version") if isinstance(data, dict) else None
    if isinstance(version, str) and version.split(".", 1)[0].isdigit() and int(version.split(".", 1)[0]) != SUPPORTED_MAJOR:
        raise ManifestError(
            f"Unsupported manifest_version {version!r}: this vision-runtime supports {SUPPORTED_MAJOR}.x. "
            "Upgrade vision-runtime or re-export the model."
        )
    errors = validate_manifest_dict(data)
    if not errors and strict_schema:
        errors = _jsonschema_errors(data)
    if errors:
        raise ManifestError("Invalid model manifest:\n  - " + "\n  - ".join(errors))

    inp = data["input"]
    pre = data["preprocessing"]
    post = data["postprocessing"]
    rt = data["runtime"]
    known_pre = {"resize", "resize_mode", "interpolation", "scale", "normalization"}
    known_post = {"type", "threshold", "top_k", "params"}
    params = dict(post.get("params") or {})
    params.update({k: v for k, v in post.items() if k not in known_post})
    dtype = inp.get("dtype", "float32")
    return Manifest(
        manifest_version=data["manifest_version"],
        model_id=data["model_id"],
        model_version=str(data["model_version"]),
        task=data["task"],
        framework=data["framework"],
        architecture=data["architecture"],
        export_format=data["export_format"],
        model_file=data["model_file"],
        input=InputSpec(
            name=inp["name"],
            shape=tuple(inp["shape"]),
            dtype=dtype,
            layout=inp.get("layout", "NCHW"),
            color_space=inp.get("color_space", "RGB"),
            dynamic_batch=bool(inp.get("dynamic_batch", not isinstance(inp["shape"][0], int))),
        ),
        preprocessing=PreprocessingSpec(
            resize=(int(pre["resize"][0]), int(pre["resize"][1])),
            resize_mode=pre.get("resize_mode", "stretch"),
            interpolation=pre.get("interpolation", "bilinear"),
            scale=float(pre.get("scale", 1.0 / 255.0)),
            normalization=pre.get("normalization"),
            extra={k: v for k, v in pre.items() if k not in known_pre},
        ),
        outputs=tuple(
            OutputSpec(name=o["name"], kind=o["kind"], shape=tuple(o["shape"]) if o.get("shape") else None,
                       description=o.get("description", ""))
            for o in data["outputs"]
        ),
        postprocessing=PostprocessingSpec(
            type=post["type"],
            threshold=float(post["threshold"]) if post.get("threshold") is not None else None,
            top_k=post.get("top_k"),
            params=params,
        ),
        runtime=RuntimeSpec(
            backend=rt["backend"],
            opset=rt.get("opset"),
            min_runtime_version=rt.get("min_runtime_version"),
            requires=tuple(rt.get("requires") or ()),
        ),
        classes=tuple(data.get("classes") or ()),
        name=data.get("name"),
        created_at=data.get("created_at"),
        training=dict(data.get("training") or {}),
        metrics=dict(data.get("metrics") or {}),
        extra=dict(data.get("extra") or {}),
        raw=dict(data),
    )


def load_manifest(path: str | Path) -> Manifest:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ManifestError(f"Manifest not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ManifestError(f"Manifest is not valid JSON ({path}): {exc}") from exc
    return parse_manifest(data)
