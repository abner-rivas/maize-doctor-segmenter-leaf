"""Exportación del checkpoint YOLO-seg a ONNX / TFLite con manifiesto de procedencia.

Ultralytics escribe el exportado junto al ``.pt`` de origen. Para no ensuciar
``outputs/leaf_detection/models`` el checkpoint se copia primero a un directorio de
exportación identificado por su SHA-256, y todo artefacto derivado queda allí:

    <export_root>/<sha256[:12]>/
        doctor_maiz_leaf_segmenter.pt        copia verificada del origen
        doctor_maiz_leaf_segmenter.onnx      (format=onnx)
        doctor_maiz_leaf_segmenter_saved_model/...float32.tflite  (format=tflite)
        labels.json                          {"0": "maize_leaf"}
        segmentation_runtime.json            umbrales de inferencia a replicar
        export_summary.json                  manifiesto consolidado
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

EXPECTED_ULTRALYTICS_VERSION = "8.4.104"
SUPPORTED_FORMATS = ("onnx", "tflite")
EXPORT_STEM = "doctor_maiz_leaf_segmenter"
DEFAULT_LABELS: dict[str, str] = {"0": "maize_leaf"}
RUNTIME_KEYS = (
    "model",
    "image_size",
    "proposal_confidence_threshold",
    "selection_confidence_threshold",
    "iou_threshold",
    "max_detections",
    "output_profile",
    "target_size",
    "min_mask_area_ratio",
    "background_value",
    "selection_weights",
    "fallback",
)


class SegmenterExportError(RuntimeError):
    """Se lanza cuando la exportación o su verificación no son válidas."""


@dataclass(frozen=True)
class ExportedArtifact:
    """Un artefacto exportado y su identidad."""

    format: str
    path: str
    sha256: str
    size_bytes: int
    half: bool
    int8: bool


@dataclass
class ExportSummary:
    """Manifiesto consolidado de una exportación."""

    status: str
    source_checkpoint: str
    source_checkpoint_sha256: str
    export_dir: str
    image_size: int
    ultralytics_version: str
    artifacts: list[ExportedArtifact] = field(default_factory=list)
    parity: dict[str, Any] = field(default_factory=dict)
    evaluation: dict[str, Any] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_LABELS))
    runtime: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    created_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Serializa el manifiesto a tipos JSON."""
        return asdict(self)


def sha256_path(path: Path) -> str:
    """SHA-256 de un archivo, o de un directorio como digest de (ruta relativa, hash).

    @param {Path} path Archivo o directorio exportado.
    @returns {str} Digest hexadecimal.
    """
    if path.is_file():
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    if path.is_dir():
        digest = hashlib.sha256()
        for child in sorted(p for p in path.rglob("*") if p.is_file()):
            digest.update(child.relative_to(path).as_posix().encode())
            digest.update(b"\0")
            digest.update(sha256_path(child).encode())
            digest.update(b"\n")
        return digest.hexdigest()
    raise FileNotFoundError(path)


def path_size(path: Path) -> int:
    """Tamaño en bytes de un archivo o de todos los archivos de un directorio."""
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Escribe JSON de forma atómica (``fsync`` + ``os.replace``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(serialized)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def normalize_formats(formats: Sequence[str] | str) -> tuple[str, ...]:
    """Valida y normaliza la lista de formatos pedida (CSV o secuencia).

    @param {Sequence[str]|str} formats Formatos pedidos, p. ej. ``"onnx,tflite"``.
    @returns {tuple[str, ...]} Formatos únicos, en el orden pedido.
    """
    raw = formats.split(",") if isinstance(formats, str) else list(formats)
    normalized: list[str] = []
    for item in raw:
        name = item.strip().lower()
        if not name:
            continue
        if name not in SUPPORTED_FORMATS:
            raise SegmenterExportError(
                f"Formato no soportado: {name!r}; use uno de {SUPPORTED_FORMATS}"
            )
        if name not in normalized:
            normalized.append(name)
    if not normalized:
        raise SegmenterExportError("Debe pedir al menos un formato de exportación")
    return tuple(normalized)


def runtime_contract(segmentation: Mapping[str, Any]) -> dict[str, Any]:
    """Extrae del config los parámetros que un runtime externo debe replicar.

    El exportado sólo contiene la red: umbrales, selección y perfil de salida viven en
    ``config/segmentation.yaml`` y deben viajar junto al modelo.
    """
    return {key: segmentation[key] for key in RUNTIME_KEYS if key in segmentation}


def export_directory(export_root: Path, checkpoint_sha256: str) -> Path:
    """Directorio de exportación identificado por el hash del checkpoint."""
    return export_root / checkpoint_sha256[:12]


def stage_checkpoint(checkpoint: Path, export_dir: Path) -> tuple[Path, str]:
    """Copia el checkpoint al directorio de exportación y verifica la copia.

    @param {Path} checkpoint ``.pt`` de origen.
    @param {Path} export_dir Directorio de exportación.
    @returns {tuple[Path, str]} Ruta de la copia y su SHA-256.
    """
    source = checkpoint.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"No existe el checkpoint a exportar: {source}")
    if source.suffix != ".pt":
        raise SegmenterExportError(f"Se esperaba un checkpoint .pt: {source}")
    source_sha = sha256_path(source)
    export_dir.mkdir(parents=True, exist_ok=True)
    staged = export_dir / f"{EXPORT_STEM}.pt"
    if not staged.is_file() or sha256_path(staged) != source_sha:
        shutil.copy2(source, staged)
    if sha256_path(staged) != source_sha:
        raise SegmenterExportError("La copia del checkpoint no coincide con el origen")
    return staged, source_sha


def _require_ultralytics(expected_version: str) -> Any:
    try:
        import ultralytics  # pyright: ignore[reportMissingImports]
        from ultralytics import YOLO  # pyright: ignore[reportMissingImports]
    except ImportError as exc:  # pragma: no cover - depende del entorno
        raise SegmenterExportError(
            "Ultralytics no está instalado: pip install -e '.[segmentation,export]'"
        ) from exc
    version = str(ultralytics.__version__)
    if version != expected_version:
        raise SegmenterExportError(
            f"Ultralytics incompatible con el checkpoint: {version} != {expected_version}"
        )
    return YOLO


def export_checkpoint(
    staged_checkpoint: Path,
    format_name: str,
    *,
    image_size: int,
    half: bool = False,
    int8: bool = False,
    calibration_data: Path | None = None,
    device: str = "cpu",
    expected_version: str = EXPECTED_ULTRALYTICS_VERSION,
) -> ExportedArtifact:
    """Exporta el checkpoint a un formato y registra la identidad del resultado.

    @param {Path} staged_checkpoint Copia verificada del ``.pt``.
    @param {str} format_name ``onnx`` o ``tflite``.
    @param {int} image_size Lado de entrada fijo (el mismo que usa la inferencia).
    @param {bool} half Exporta en FP16.
    @param {bool} int8 Cuantiza a INT8 (requiere ``calibration_data``).
    @param {Path|None} calibration_data ``dataset.yaml`` para calibrar INT8.
    @param {str} device Dispositivo de exportación.
    @returns {ExportedArtifact} Artefacto con ruta, hash y tamaño.
    """
    if format_name not in SUPPORTED_FORMATS:
        raise SegmenterExportError(f"Formato no soportado: {format_name!r}")
    if half and int8:
        raise SegmenterExportError("half e int8 son mutuamente excluyentes")
    if int8 and calibration_data is None:
        raise SegmenterExportError("int8 requiere calibration_data (dataset.yaml)")
    yolo = _require_ultralytics(expected_version)
    model = yolo(str(staged_checkpoint), task="segment")
    kwargs: dict[str, Any] = {
        "format": format_name,
        "imgsz": image_size,
        "half": half,
        "int8": int8,
        "dynamic": False,
        "device": device,
        "verbose": False,
    }
    if format_name == "onnx":
        kwargs["simplify"] = True
    if int8 and calibration_data is not None:
        kwargs["data"] = str(calibration_data)
    try:
        produced = model.export(**kwargs)
    except Exception as exc:  # noqa: BLE001 - se reexpone con contexto del formato
        raise SegmenterExportError(f"Falló la exportación a {format_name}: {exc}") from exc
    if not produced:
        raise SegmenterExportError(f"Ultralytics no devolvió la ruta del {format_name}")
    path = Path(str(produced)).resolve()
    if format_name == "tflite" and path.is_dir():
        candidates = sorted(path.glob("*.tflite"))
        if not candidates:
            raise SegmenterExportError(f"No se encontró ningún .tflite en {path}")
        path = candidates[0]
    if not path.exists():
        raise SegmenterExportError(f"El exportado no existe: {path}")
    if not path.is_relative_to(staged_checkpoint.parent.resolve()):
        raise SegmenterExportError(f"El exportado quedó fuera del directorio: {path}")
    return ExportedArtifact(
        format=format_name,
        path=str(path),
        sha256=sha256_path(path),
        size_bytes=path_size(path),
        half=half,
        int8=int8,
    )


def write_sidecars(
    export_dir: Path,
    *,
    labels: Mapping[str, str],
    runtime: Mapping[str, Any],
) -> None:
    """Escribe ``labels.json`` y ``segmentation_runtime.json`` junto al exportado."""
    write_json_atomic(export_dir / "labels.json", dict(labels))
    write_json_atomic(export_dir / "segmentation_runtime.json", dict(runtime))


def finalize_summary(summary: ExportSummary, export_dir: Path) -> Path:
    """Decide el estado final y escribe ``export_summary.json``.

    El estado es ``passed`` sólo si cada formato pedido tiene paridad aprobada (o la
    paridad se omitió explícitamente) y ninguna evaluación quedó marcada como fallida.
    """
    failed: list[str] = []
    for fmt, result in summary.parity.items():
        if isinstance(result, Mapping) and result.get("passed") is False:
            failed.append(f"parity:{fmt}")
    for fmt, result in summary.evaluation.items():
        if isinstance(result, Mapping) and result.get("passed") is False:
            failed.append(f"evaluation:{fmt}")
    summary.status = "failed" if failed else "passed"
    if failed:
        summary.warnings.append("Gates fallidos: " + ", ".join(failed))
    path = export_dir / "export_summary.json"
    write_json_atomic(path, summary.to_dict())
    return path
