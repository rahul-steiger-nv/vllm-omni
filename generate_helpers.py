# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Generate reviewable Cosmos3 videos and one-shot performance metadata."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any


_CUTE_ATTENTION_BACKENDS = {"CUTE_NVFP4", "CUTE_NVFP4_HYBRID"}


def _bootstrap_attention_backend() -> str | None:
    backend = os.environ.get("DIFFUSION_ATTENTION_BACKEND")
    if not backend:
        return None
    backend = backend.strip().upper()
    os.environ["DIFFUSION_ATTENTION_BACKEND"] = backend
    if backend in _CUTE_ATTENTION_BACKENDS:
        from vllm_omni.diffusion.attention.backends.cute_nvfp4.bootstrap import (
            activate_local_cute_dsl,
        )

        activate_local_cute_dsl()
    return backend


ATTENTION_BACKEND = _bootstrap_attention_backend()

import numpy as np  # noqa: E402
import torch  # noqa: E402

EVALUATION_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = EVALUATION_DIR / "prompts"
DEFAULT_PROMPT_FILE = PROMPTS_DIR / "default_prompt.json"
DEFAULT_NEGATIVE_PROMPT_FILE = PROMPTS_DIR / "negative_prompt.json"
DEFAULT_PAIBENCH_PROMPTS_FILE = PROMPTS_DIR / "upsampled_paibench_prompts.json"
DEFAULT_OUTPUT_DIR = EVALUATION_DIR / "results"
DEFAULT_MODEL = "nvidia/Cosmos3-Nano"

SWEEP_PROMPTS = (
    "A storm trooper vacuuming the beach.",
    (
        "A humanoid robot walks through a futuristic warehouse, inspecting "
        "shelves of mechanical components. Photorealistic, cinematic lighting."
    ),
    "A squirrel eating a hamburger.",
)


def _attention_config() -> dict[str, str | None]:
    backend = os.environ.get("DIFFUSION_ATTENTION_BACKEND")
    return {
        "backend": backend,
        "bf16_steps": os.environ.get("VLLM_OMNI_CUTE_NVFP4_BF16_STEPS"),
        "bf16_layers": os.environ.get("VLLM_OMNI_CUTE_NVFP4_BF16_LAYERS"),
        "bf16_roles": os.environ.get("VLLM_OMNI_CUTE_NVFP4_BF16_ROLES"),
        "causal_backend": os.environ.get("VLLM_OMNI_CUTE_NVFP4_CAUSAL_BACKEND"),
    }


def _structured_prompt(value: Any, label: str) -> str:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid structured prompt JSON for {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Structured prompt for {label} must contain a JSON object")
    return json.dumps(value, separators=(",", ":"))


def _json_prompt(path: Path) -> str:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Prompt file does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid prompt JSON file {path}: {exc}") from exc
    return _structured_prompt(value, str(path))


def _slugify(value: str, fallback: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug[:64] or fallback


def _make_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _make_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_make_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return str(value)


def _worker_peak_memory_mb(result: Any) -> float:
    if isinstance(result, list):
        result = result[0] if result else None
    if result is None:
        return 0.0
    value = getattr(result, "peak_memory_mb", 0.0)
    if not value:
        inner = getattr(result, "request_output", None)
        if isinstance(inner, list):
            inner = inner[0] if inner else None
        value = getattr(inner, "peak_memory_mb", 0.0)
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _request_metrics(result: Any) -> dict[str, Any]:
    if isinstance(result, list):
        result = result[0] if result else None
    if result is None:
        return {}
    metrics = getattr(result, "metrics", None)
    if not metrics:
        inner = getattr(result, "request_output", None)
        if isinstance(inner, list):
            inner = inner[0] if inner else None
        metrics = getattr(inner, "metrics", None)
    return _make_jsonable(metrics or {})


def _extract_frames(value: Any) -> Any:
    from vllm_omni.outputs import OmniRequestOutput

    if isinstance(value, OmniRequestOutput):
        request_output = getattr(value, "request_output", None)
        if value.is_pipeline_output and request_output is not None:
            return _extract_frames(request_output)
        if value.images:
            return _extract_frames(value.images[0] if len(value.images) == 1 else value.images)
        raise ValueError("No video frames found in OmniRequestOutput.")
    if isinstance(value, dict):
        frames = value.get("frames")
        if frames is None:
            frames = value.get("video")
        if frames is None:
            raise ValueError("Video output dictionary has no 'frames' or 'video' entry.")
        return _extract_frames(frames)
    if isinstance(value, tuple) and len(value) == 2:
        return _extract_frames(value[0])
    if isinstance(value, list):
        if not value:
            raise ValueError("Video output is empty.")
        first = value[0]
        if isinstance(first, (OmniRequestOutput, dict, tuple, list)):
            return _extract_frames(first)
        return value
    return value


def _frame_to_numpy(frame: Any) -> np.ndarray:
    if isinstance(frame, torch.Tensor):
        tensor = frame.detach().cpu()
        if tensor.ndim == 4 and tensor.shape[0] == 1:
            tensor = tensor[0]
        if tensor.ndim == 3 and tensor.shape[0] in (3, 4):
            tensor = tensor.permute(1, 2, 0)
        array = tensor.float().numpy()
    elif isinstance(frame, np.ndarray):
        array = frame
    else:
        from PIL import Image

        if not isinstance(frame, Image.Image):
            raise TypeError(f"Unsupported video frame type: {type(frame).__name__}")
        array = np.asarray(frame)

    if np.issubdtype(array.dtype, np.integer):
        return array.astype(np.float32) / 255.0
    array = array.astype(np.float32)
    if array.size and float(array.min()) < 0:
        array = array * 0.5 + 0.5
    return np.clip(array, 0.0, 1.0)


def _normalize_video(frames: Any) -> list[np.ndarray]:
    if isinstance(frames, torch.Tensor):
        tensor = frames.detach().cpu()
        if tensor.ndim == 5:
            tensor = tensor[0]
        if tensor.ndim == 4 and tensor.shape[0] in (3, 4):
            tensor = tensor.permute(1, 2, 3, 0)
        if tensor.ndim != 4:
            raise ValueError(f"Expected rank-4 video tensor, got shape {tuple(tensor.shape)}")
        frames = list(tensor)
    elif isinstance(frames, np.ndarray):
        if frames.ndim == 5:
            frames = frames[0]
        if frames.ndim != 4:
            raise ValueError(f"Expected rank-4 video array, got shape {frames.shape}")
        frames = list(frames)
    if not isinstance(frames, list) or not frames:
        raise ValueError("Could not normalize video frames.")
    return [_frame_to_numpy(frame) for frame in frames]


def _save_video(result: Any, path: Path, fps: int) -> None:
    from diffusers.utils import export_to_video

    frames = _normalize_video(_extract_frames(result))
    export_to_video(frames, str(path), fps=fps)


def _paibench_cases(args: argparse.Namespace) -> list[dict[str, Any]]:
    try:
        entries = json.loads(args.paibench_prompts_file.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"PAI Bench prompt file does not exist: {args.paibench_prompts_file}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid PAI Bench JSON file {args.paibench_prompts_file}: {exc}") from exc
    if not isinstance(entries, list):
        raise ValueError("PAI Bench prompt file must contain a JSON list")
    if args.num_samples < 1:
        raise ValueError("--num-samples must be at least 1")
    if args.num_samples > len(entries):
        raise ValueError(
            f"--num-samples={args.num_samples} exceeds the {len(entries)} available PAI Bench prompts"
        )

    source_indices = list(range(len(entries)))
    random.Random(args.sample_seed).shuffle(source_indices)
    source_indices = source_indices[: args.num_samples]

    cases = []
    for source_index in source_indices:
        entry = entries[source_index]
        if not isinstance(entry, dict):
            raise ValueError(f"PAI Bench entry {source_index} must be a JSON object")
        if "upsampled_prompt" not in entry:
            raise ValueError(f"PAI Bench entry {source_index} has no 'upsampled_prompt'")
        reference_video = str(entry.get("reference_video", ""))
        reference_stem = Path(reference_video).stem or "sample"
        cases.append(
            {
                "slug": f"paibench_{source_index:04d}_{reference_stem}",
                "prompt": _structured_prompt(
                    entry["upsampled_prompt"],
                    f"PAI Bench entry {source_index}",
                ),
                "seed_offset": source_index,
                "metadata": {
                    "source": "paibench",
                    "source_index": source_index,
                    "prompt_en": entry.get("prompt_en"),
                    "dimensions": entry.get("dimension"),
                    "reference_video": reference_video,
                },
            }
        )
    return cases


def _prompt_cases(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.paibench:
        return _paibench_cases(args)
    if args.sweep:
        return [
            {
                "slug": _slugify(prompt, f"prompt_{index}"),
                "prompt": prompt,
                "seed_offset": index,
                "metadata": {"source": "sweep", "source_index": index},
            }
            for index, prompt in enumerate(SWEEP_PROMPTS)
        ]
    return [
        {
            "slug": "robotic_arm_mannequin",
            "prompt": _json_prompt(args.default_prompt_file),
            "seed_offset": 0,
            "metadata": {
                "source": "default_prompt",
                "prompt_file": str(args.default_prompt_file),
            },
        }
    ]


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.write_text(json.dumps(_make_jsonable(manifest), indent=2) + "\n", encoding="utf-8")


def _load_resume_manifest(
    path: Path,
    expected: dict[str, Any],
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Cannot skip existing outputs with invalid manifest {path}: {exc}") from exc
    mismatches = [
        key for key, expected_value in expected.items() if manifest.get(key) != expected_value
    ]
    if mismatches:
        raise ValueError(
            f"Cannot skip existing outputs because {path} does not match "
            f"the current run fields: {', '.join(mismatches)}"
        )
    return manifest


def _resume_result(
    existing_results: dict[int, dict[str, Any]],
    index: int,
    case: dict[str, Any],
    seed: int,
    output_path: Path,
) -> dict[str, Any] | None:
    if not output_path.is_file():
        return None
    existing = existing_results.get(index)
    if (
        existing is not None
        and existing.get("slug") == case["slug"]
        and existing.get("seed") == seed
        and existing.get("output") == str(output_path)
    ):
        return existing
    return {
        "index": index,
        "slug": case["slug"],
        "prompt": case["prompt"],
        "prompt_metadata": case["metadata"],
        "seed": seed,
        "output": str(output_path),
        "generation_ms": None,
        "export_ms": None,
        "worker_peak_memory_mb": None,
        "request_metrics": {},
        "reused_existing": True,
    }


def run(args: argparse.Namespace) -> None:
    from vllm_omni.diffusion.data import (
        AttentionConfig,
        AttentionSpec,
        AttnQuantSpec,
        DiffusionParallelConfig,
    )
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    variant = _slugify(args.variant_name, "variant")
    mode = "paibench" if args.paibench else ("sweep" if args.sweep else "default")
    result_dir = args.output_dir / variant / mode
    result_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = result_dir / "manifest.json"

    negative_prompt = _json_prompt(args.negative_prompt_file)
    prompt_cases = _prompt_cases(args)
    world_size = args.cfg_parallel_size * args.ulysses_degree
    vae_patch_parallel_size = args.vae_patch_parallel_size or world_size
    parallel_config = DiffusionParallelConfig(
        cfg_parallel_size=args.cfg_parallel_size,
        ulysses_degree=args.ulysses_degree,
        vae_patch_parallel_size=vae_patch_parallel_size,
        vae_parallel_mode=args.vae_parallel_mode,
    )
    workload = {
        "height": args.height,
        "width": args.width,
        "num_frames": args.num_frames,
        "fps": args.fps,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "flow_shift": args.flow_shift,
        "max_sequence_length": args.max_sequence_length,
        "base_seed": args.seed,
    }
    parallelism = {
        "cfg_parallel_size": args.cfg_parallel_size,
        "ulysses_degree": args.ulysses_degree,
        "world_size": world_size,
        "vae_patch_parallel_size": vae_patch_parallel_size,
        "vae_parallel_mode": args.vae_parallel_mode,
    }
    diffusion_attention_config = None
    if args.flashinfer_qk16_v8:
        quant = AttnQuantSpec(
            dtype_qk="bfloat16",
            dtype_vo="fp8_e4m3",
            flashinfer_backend="auto",
        )
        diffusion_attention_config = AttentionConfig(
            default=AttentionSpec(backend="FLASHINFER_ATTN", quant=quant)
        )
        attention = {
            "backend": "FLASHINFER_ATTN",
            "quant": {
                "dtype_qk": quant.dtype_qk,
                "dtype_vo": quant.dtype_vo,
                "flashinfer_backend": quant.flashinfer_backend,
            },
        }
    elif ATTENTION_BACKEND == "NATTEN_FNA":
        from vllm_omni.diffusion.data import NattenFNASpec

        # The environment variable selects this benchmark variant. Remove it
        # before model construction so only the Cosmos generator role uses FNA;
        # causal understanding attention keeps the platform BF16 backend.
        os.environ.pop("DIFFUSION_ATTENTION_BACKEND", None)
        natten_fna = NattenFNASpec(
            window_size=tuple(args.natten_fna_window_size),
            stride=tuple(args.natten_fna_stride),
            dense_steps=args.natten_fna_dense_steps,
            dense_layers=args.natten_fna_dense_layers,
        )
        diffusion_attention_config = AttentionConfig(
            per_role={
                "cosmos3.generator": AttentionSpec(
                    backend="NATTEN_FNA",
                    natten_fna=natten_fna,
                )
            }
        )
        attention = {
            "backend": "NATTEN_FNA",
            "role": "cosmos3.generator",
            "natten_fna": {
                "window_size": natten_fna.window_size,
                "stride": natten_fna.stride,
                "q_tile_shape": natten_fna.q_tile_shape,
                "kv_tile_shape": natten_fna.kv_tile_shape,
                "dense_steps": natten_fna.dense_steps,
                "dense_layers": sorted(natten_fna.dense_layer_indices or ()),
            },
        }
    else:
        attention = _attention_config()
    prompt_selection = {
        "paibench_prompts_file": str(args.paibench_prompts_file) if args.paibench else None,
        "num_samples": args.num_samples if args.paibench else len(prompt_cases),
        "sample_seed": args.sample_seed if args.paibench else None,
    }
    existing_manifest = None
    if args.skip_existing:
        existing_manifest = _load_resume_manifest(
            manifest_path,
            {
                "mode": mode,
                "variant_name": args.variant_name,
                "model": args.model,
                "quantization": args.quantization,
                "linear_backend": args.linear_backend,
                "attention": attention,
                "workload": workload,
                "parallelism": parallelism,
                "prompt_selection": prompt_selection,
            },
        )
    existing_results = {
        item["index"]: item
        for item in (existing_manifest or {}).get("results", [])
        if isinstance(item, dict) and isinstance(item.get("index"), int)
    }
    omni_kwargs: dict[str, Any] = {
        "model": args.model,
        "model_class_name": "Cosmos3OmniDiffusersPipeline",
        "model_config": {"guardrails": False},
        "parallel_config": parallel_config,
        "enforce_eager": args.enforce_eager,
        "linear_backend": args.linear_backend,
    }
    if args.quantization is not None:
        omni_kwargs["quantization"] = args.quantization
    if diffusion_attention_config is not None:
        omni_kwargs["diffusion_attention_config"] = diffusion_attention_config

    load_start = time.perf_counter()
    omni = Omni(**omni_kwargs)
    load_ms = (time.perf_counter() - load_start) * 1000

    manifest: dict[str, Any] = {
        "status": "running",
        "mode": mode,
        "variant_name": args.variant_name,
        "model": args.model,
        "quantization": args.quantization,
        "linear_backend": args.linear_backend,
        "attention": attention,
        "model_load_ms": load_ms,
        "workload": workload,
        "parallelism": parallelism,
        "negative_prompt_file": str(args.negative_prompt_file),
        "prompt_selection": prompt_selection,
        "results": [],
    }
    _write_manifest(manifest_path, manifest)

    for index, case in enumerate(prompt_cases):
        slug = case["slug"]
        prompt = case["prompt"]
        seed = args.seed + case["seed_offset"]
        index_width = 3 if args.paibench else 2
        output_path = result_dir / f"{index:0{index_width}d}_{slug}.mp4"
        resumed = _resume_result(existing_results, index, case, seed, output_path)
        if args.skip_existing and resumed is not None:
            manifest["results"].append(resumed)
            _write_manifest(manifest_path, manifest)
            print(f"[{index + 1}/{len(prompt_cases)}] Skipping existing {output_path}", flush=True)
            continue
        generator = torch.Generator(device="cuda").manual_seed(seed)
        sampling = OmniDiffusionSamplingParams(
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
        )
        sampling.extra_args.update(
            {
                "flow_shift": args.flow_shift,
                "max_sequence_length": args.max_sequence_length,
                "guardrails": False,
                "use_resolution_template": False,
                "use_duration_template": False,
            }
        )

        print(f"[{index + 1}/{len(prompt_cases)}] Generating {slug} (seed={seed})", flush=True)
        generation_start = time.perf_counter()
        output = omni.generate(
            {"prompt": prompt, "negative_prompt": negative_prompt},
            sampling,
        )
        generation_ms = (time.perf_counter() - generation_start) * 1000
        export_start = time.perf_counter()
        _save_video(output, output_path, args.fps)
        export_ms = (time.perf_counter() - export_start) * 1000

        manifest["results"].append(
            {
                "index": index,
                "slug": slug,
                "prompt": prompt,
                "prompt_metadata": case["metadata"],
                "seed": seed,
                "output": str(output_path),
                "generation_ms": generation_ms,
                "export_ms": export_ms,
                "worker_peak_memory_mb": _worker_peak_memory_mb(output),
                "request_metrics": _request_metrics(output),
            }
        )
        _write_manifest(manifest_path, manifest)
        print(
            f"Saved {output_path} (generation={generation_ms:.2f} ms, export={export_ms:.2f} ms)",
            flush=True,
        )

    manifest["status"] = "complete"
    known_generation_times = [
        item["generation_ms"]
        for item in manifest["results"]
        if isinstance(item.get("generation_ms"), (int, float))
    ]
    manifest["total_generation_ms"] = sum(known_generation_times)
    manifest["reused_existing_count"] = sum(
        bool(item.get("reused_existing")) for item in manifest["results"]
    )
    _write_manifest(manifest_path, manifest)
    print(f"Evaluation complete. Manifest: {manifest_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Cosmos3 quality-review videos and one-shot performance metadata."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID or local checkpoint path.")
    parser.add_argument("--variant-name", default="bf16", help="Name used for the result subdirectory and manifest.")
    parser.add_argument(
        "--quantization",
        default=None,
        help="Optional online quantization method, e.g. fp8. Omit for BF16 and pre-quantized checkpoints.",
    )
    parser.add_argument(
        "--flashinfer-qk16-v8",
        action="store_true",
        help="Use FlashInfer attention with BF16 Q/K and FP8 E4M3 V.",
    )
    parser.add_argument(
        "--natten-fna-dense-steps",
        type=int,
        default=12,
        help="Keep this many initial denoising steps dense when NATTEN_FNA is selected.",
    )
    parser.add_argument(
        "--natten-fna-window-size",
        type=int,
        nargs=3,
        default=(18, 16, 24),
        metavar=("T", "H", "W"),
        help="NATTEN FNA temporal and spatial neighborhood size.",
    )
    parser.add_argument(
        "--natten-fna-stride",
        type=int,
        nargs=3,
        default=(1, 8, 8),
        metavar=("T", "H", "W"),
        help="NATTEN FNA temporal and spatial stride.",
    )
    parser.add_argument(
        "--natten-fna-dense-layers",
        default="27-35",
        help="Generation-layer selector kept dense at every step when NATTEN_FNA is selected.",
    )
    parser.add_argument("--linear-backend", default="auto")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--sweep",
        action="store_true",
        help="Generate the three-prompt sweep instead of the default JSON prompt.",
    )
    mode_group.add_argument(
        "--paibench",
        action="store_true",
        help="Generate a seeded random subset of upsampled PAI Bench prompts.",
    )
    parser.add_argument("--default-prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--negative-prompt-file", type=Path, default=DEFAULT_NEGATIVE_PROMPT_FILE)
    parser.add_argument(
        "--paibench-prompts-file",
        type=Path,
        default=DEFAULT_PAIBENCH_PROMPTS_FILE,
    )
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--num-frames", type=int, default=189)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--num-inference-steps", type=int, default=35)
    parser.add_argument("--guidance-scale", type=float, default=6.0)
    parser.add_argument("--flow-shift", type=float, default=10.0)
    parser.add_argument("--max-sequence-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cfg-parallel-size", type=int, choices=(1, 2), default=2)
    parser.add_argument("--ulysses-degree", type=int, default=2)
    parser.add_argument(
        "--vae-patch-parallel-size",
        type=int,
        default=None,
        help="VAE decode ranks. Defaults to the CFG×Ulysses world size.",
    )
    parser.add_argument(
        "--vae-parallel-mode",
        choices=("tile", "spatial_shard_height", "spatial_shard_width"),
        default="spatial_shard_width",
    )
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help=(
            "Reuse matching existing videos and manifest entries. Existing videos "
            "without manifest metadata are retained with timing fields set to null."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
