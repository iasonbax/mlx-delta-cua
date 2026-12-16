"""Model compatibility & Apple Silicon memory guard for Vision Harness.

Validates a Hugging Face repo ID or local directory *before* downloading multi-GB
weights, and verifies the loaded MLX model/processor interface before streaming
vision tokens directly into `inputs_embeds` and 3D mRoPE `position_ids`.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download, scan_cache_dir

SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4",
        "qwen4_moe",
        "qwen4_exp",
    }
)

REQUIRED_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
)


class IncompatibleModelError(ValueError):
    """Raised when a model lacks prerequisites for direct 3D-mRoPE vision streaming."""


@dataclass(frozen=True)
class ModelCheck:
    repo_id: str
    model_type: str
    token_edge_px: int
    estimated_gb: float | None
    ram_gb: float
    warnings: tuple[str, ...] = ()


def system_ram_gb() -> float:
    try:
        total_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return round(total_bytes / (1024**3), 1)
    except (AttributeError, ValueError, OSError):
        return 16.0


def _load_config_dict(repo_or_path: str) -> tuple[dict[str, Any], float | None]:
    """Loads only `config.json` (~4 KB) plus cached/index weight size if known."""
    p = Path(repo_or_path).expanduser()
    if p.is_dir():
        cfg_file = p / "config.json"
        if not cfg_file.exists():
            raise IncompatibleModelError(f"Kein config.json im lokalen Ordner '{p}'.")
        size_bytes = sum(f.stat().st_size for f in p.glob("*.safetensors"))
        est_gb = round(size_bytes / 1e9, 1) if size_bytes > 0 else None
        return json.loads(cfg_file.read_text()), est_gb

    # Check local Hugging Face cache first (zero network needed when cached).
    cached_gb: float | None = None
    try:
        cache_info = scan_cache_dir()
        for repo in cache_info.repos:
            if repo.repo_id == repo_or_path:
                cached_gb = round(repo.size_on_disk / 1e9, 1)
                break
    except Exception:
        pass

    try:
        cfg_path = hf_hub_download(repo_or_path, "config.json")
    except Exception as exc:
        raise IncompatibleModelError(
            f"Konnte config.json für '{repo_or_path}' nicht laden ({exc}). "
            "Prüfe Repo-ID oder Internetverbindung."
        ) from exc

    cfg = json.loads(Path(cfg_path).read_text())

    # If not cached yet, try reading total weight bytes from model.safetensors.index.json (~50 KB).
    if cached_gb is None:
        try:
            idx_path = hf_hub_download(repo_or_path, "model.safetensors.index.json")
            idx = json.loads(Path(idx_path).read_text())
            total_size = idx.get("metadata", {}).get("total_size")
            if isinstance(total_size, (int, float)) and total_size > 0:
                cached_gb = round(float(total_size) / 1e9, 1)
        except Exception:
            pass

    return cfg, cached_gb


def validate_config_dict(
    cfg: dict[str, Any],
    repo_id: str,
    *,
    estimated_gb: float | None = None,
    ram_gb: float | None = None,
) -> ModelCheck:
    """Validates a model's `config.json` against all Vision Harness prerequisites."""
    ram = system_ram_gb() if ram_gb is None else ram_gb
    model_type = str(cfg.get("model_type", "")).lower()
    vision_cfg = cfg.get("vision_config")

    # 1. Must be a Vision-Language Model (VLM), not a text-only LLM.
    if not isinstance(vision_cfg, dict) or not vision_cfg:
        raise IncompatibleModelError(
            f"'{repo_id}' ist ein reines Text-Modell ohne Vision-Encoder "
            f"(model_type='{model_type or 'unbekannt'}'). "
            "Für Vision Harness wird ein multimodales Qwen3.5- oder Qwen4-MLX-Modell benötigt."
        )

    # 2. Must use Qwen3.5 / Qwen4 3D-mRoPE + 0-1000 grounding architecture.
    if model_type in {"qwen2_5_vl", "qwen2_vl"}:
        raise IncompatibleModelError(
            f"'{repo_id}' nutzt '{model_type}' (absolute Pixelkoordinaten statt 0–1000-Grounding). "
            "Bitte ein Qwen3.5- oder Qwen4-MLX-Modell wählen."
        )

    if model_type in {"qwen3_vl", "qwen3_vl_moe"}:
        deepstack = vision_cfg.get("deepstack_visual_indexes") or []
        if deepstack:
            raise IncompatibleModelError(
                f"'{repo_id}' nutzt DeepStack-Visual-Injection (deepstack_visual_indexes={deepstack}), "
                "was beim direkten Token-Streaming in `inputs_embeds` nicht unterstützt wird. "
                "Bitte ein Qwen3.5- oder Qwen4-MLX-Modell wählen."
            )

    if model_type not in SUPPORTED_MODEL_TYPES:
        supported = ", ".join(sorted(SUPPORTED_MODEL_TYPES))
        raise IncompatibleModelError(
            f"Architektur '{model_type}' ('{repo_id}') wird vom 3D-mRoPE-Streaming-Harness nicht "
            f"unterstützt. Unterstützte Architekturen: {supported}."
        )

    # 3. DeepStack guard even on supported families.
    deepstack = vision_cfg.get("deepstack_visual_indexes") or []
    if deepstack:
        raise IncompatibleModelError(
            f"'{repo_id}' aktiviert deepstack_visual_indexes={deepstack}; "
            "direktes Vision-Token-Streaming erwartet ein reines Embedding-Interface (deepstack=[])."
        )

    # 4. Token grid dimensions must exist.
    patch_size = int(vision_cfg.get("patch_size", 0))
    merge_size = int(vision_cfg.get("spatial_merge_size", vision_cfg.get("merge_size", 0)))
    if patch_size <= 0 or merge_size <= 0:
        raise IncompatibleModelError(
            f"Ungültige Vision-Konfiguration in '{repo_id}' (patch_size={patch_size}, merge_size={merge_size})."
        )
    edge = patch_size * merge_size

    # 5. Unified Memory guard (leave headroom for macOS + KV cache).
    warnings: list[str] = []
    max_safe_gb = round(ram * 0.78, 1)
    if estimated_gb is not None:
        if estimated_gb > max_safe_gb:
            raise IncompatibleModelError(
                f"'{repo_id}' benötigt ca. {estimated_gb:.1f} GB Gewichte — das überschreitet die "
                f"sichere Grenze von ~{max_safe_gb:.1f} GB auf diesem {ram:.0f}-GB-Mac "
                "(Gefahr von macOS-Swap-Freeze). Bitte eine 4-bit- oder kleinere Variante wählen."
            )
        if estimated_gb > ram * 0.60:
            warnings.append(
                f"Großes Modell (~{estimated_gb:.1f} GB auf {ram:.0f} GB RAM): "
                "erstes Laden dauert einige Sekunden, Prefill/Decode sind langsamer als bei 4B."
            )

    # 6. Warn if not an MLX quantized checkpoint (might be unquantized PyTorch BF16 weights).
    if "quantization" not in cfg and "quantization_config" not in cfg:
        warnings.append(
            "Keine MLX-Quantisierung in config.json erkannt (evtl. unquantisiertes BF16-Modell). "
            "Für Apple Silicon werden 4-bit/8-bit-MLX-Checkpoints empfohlen."
        )

    return ModelCheck(
        repo_id=repo_id,
        model_type=model_type,
        token_edge_px=edge,
        estimated_gb=estimated_gb,
        ram_gb=ram,
        warnings=tuple(warnings),
    )


def validate_model_spec(repo_or_path: str) -> ModelCheck:
    """Pre-flight validation before downloading or loading weights."""
    cfg, est_gb = _load_config_dict(repo_or_path)
    return validate_config_dict(cfg, repo_or_path, estimated_gb=est_gb)


def validate_loaded_model(model: Any, processor: Any, repo_id: str) -> None:
    """Post-load interface check guaranteeing Session & encode() can run cleanly."""
    if not hasattr(model, "vision_tower") or model.vision_tower is None:
        raise IncompatibleModelError(f"'{repo_id}' hat keinen `vision_tower`.")
    if not hasattr(model, "language_model") or not hasattr(model.language_model, "make_cache"):
        raise IncompatibleModelError(f"'{repo_id}' hat kein kompatibles `language_model.make_cache()`.")
    if not hasattr(processor, "image_processor") or processor.image_processor is None:
        raise IncompatibleModelError(f"'{repo_id}' liefert keinen `image_processor`.")

    tok = processor.tokenizer
    missing = [
        t for t in REQUIRED_SPECIAL_TOKENS
        if tok.convert_tokens_to_ids(t) in (None, tok.unk_token_id)
    ]
    if missing:
        raise IncompatibleModelError(
            f"Tokenizer von '{repo_id}' fehlen erwartete Special-Tokens: {missing}."
        )
