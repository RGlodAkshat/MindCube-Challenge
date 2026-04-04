"""
Windows-first helpers for DeepSeek-VL2 notebook experiments.

These utilities keep the main notebook readable while giving us a practical
path for:
1. Environment readiness checks
2. Prompt subset creation
3. DeepSeek conversation formatting
4. Lightweight dataset/collator construction for PEFT SFT
5. LoRA target discovery
6. Reduced RL reward scoring
"""

from __future__ import annotations

import os
import platform
import random
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..evaluation.core.extractors import extract_answer, extract_json_from_text
from ..utils import ensure_dir, load_jsonl, save_json, save_jsonl

DEFAULT_LANGUAGE_LORA_SUFFIXES = (
    "q_proj",
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "kv_b_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass
class DeepSeekEnvironmentStatus:
    python_executable: str
    python_version: str
    platform_name: str
    is_windows: bool
    py310_available: bool
    cuda_home: Optional[str]
    cuda_path: Optional[str]
    nvcc_available: bool
    torch_version: Optional[str]
    cuda_available: Optional[bool]
    gpu_summary: Optional[str]
    notes: List[str]


@dataclass
class DeepSeekSFTConfig:
    output_dir: str
    learning_rate: float = 2e-4
    num_train_epochs: float = 1.0
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    save_steps: int = 25
    logging_steps: int = 5
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    include_projector: bool = True
    freeze_vision: bool = True
    gradient_checkpointing: bool = False


@dataclass
class DeepSeekRLPrototypeConfig:
    train_limit: int = 128
    num_generations: int = 2
    max_prompt_length: int = 768
    max_new_tokens: int = 256
    answer_reward: float = 5.0
    format_reward: float = 1.0


def _run_command(args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(args),
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
        )
    except FileNotFoundError:
        return subprocess.CompletedProcess(list(args), returncode=127, stdout="", stderr="command not found")


def _gpu_summary() -> Optional[str]:
    result = _run_command(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ]
    )
    if result.returncode != 0:
        return None
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        return None
    return " | ".join(lines)


def inspect_windows_deepseek_environment() -> DeepSeekEnvironmentStatus:
    """Summarize the current interpreter and GPU readiness for DeepSeek work."""
    notes: List[str] = []

    py310_check = _run_command(["py", "-3.10", "-c", "import sys; print(sys.version)"])
    py310_available = py310_check.returncode == 0
    if not py310_available:
        notes.append("Python 3.10 is not installed or not visible to `py -3.10`.")

    cuda_home = os.environ.get("CUDA_HOME")
    cuda_path = os.environ.get("CUDA_PATH")
    nvcc_check = _run_command(["nvcc", "--version"])
    nvcc_available = nvcc_check.returncode == 0
    if not nvcc_available:
        notes.append("CUDA toolkit is not installed or `nvcc` is not on PATH.")

    torch_version: Optional[str] = None
    cuda_available: Optional[bool] = None
    try:
        import torch

        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
        if not cuda_available:
            notes.append("PyTorch cannot currently access CUDA from this interpreter.")
    except Exception as exc:  # pragma: no cover - optional runtime detail
        notes.append(f"PyTorch import failed: {exc}")

    if platform.system() == "Windows":
        notes.append("Use DeepSeek-VL2-Tiny first; avoid DeepSeek-VL2-Small on this machine.")

    if py310_available and not nvcc_available:
        notes.append("Inference may still work without `nvcc`, but DeepSpeed-style workflows will stay fragile.")

    return DeepSeekEnvironmentStatus(
        python_executable=sys.executable,
        python_version=sys.version.split()[0],
        platform_name=platform.platform(),
        is_windows=platform.system() == "Windows",
        py310_available=py310_available,
        cuda_home=cuda_home,
        cuda_path=cuda_path,
        nvcc_available=nvcc_available,
        torch_version=torch_version,
        cuda_available=cuda_available,
        gpu_summary=_gpu_summary(),
        notes=notes,
    )


def format_environment_status(status: DeepSeekEnvironmentStatus) -> Dict[str, Any]:
    """Return a notebook-friendly dictionary summary for display."""
    return asdict(status)


def build_deepseek_user_content(prompt_text: str, image_count: int) -> str:
    """Combine image placeholders with the textual prompt."""
    image_placeholders = "\n".join("<image>" for _ in range(image_count))
    if image_placeholders:
        return f"{image_placeholders}\n{prompt_text}"
    return prompt_text


def resolve_image_paths(image_paths: Sequence[str], image_root: str = ".") -> List[str]:
    """Resolve image paths relative to the configured image root when needed."""
    resolved: List[str] = []
    root = Path(image_root)

    for image_path in image_paths:
        candidate = Path(image_path)
        if candidate.is_absolute() and candidate.exists():
            resolved.append(str(candidate))
            continue

        direct_candidate = Path.cwd() / candidate
        if direct_candidate.exists():
            resolved.append(str(direct_candidate))
            continue

        rooted_candidate = root / candidate
        if rooted_candidate.exists():
            resolved.append(str(rooted_candidate))
            continue

        resolved.append(str(rooted_candidate))

    return resolved


def format_prompt_item_for_deepseek(
    item: Dict[str, Any],
    image_root: str = ".",
    system_prompt: str = "",
) -> Dict[str, Any]:
    """Convert one MindCube prompt item into a DeepSeek-style conversation record."""
    images = resolve_image_paths(item.get("images", []), image_root=image_root)
    input_prompt = item["input_prompt"]
    grounded_output = item["grounded_output"]
    user_content = build_deepseek_user_content(input_prompt, len(images))

    return {
        "id": item.get("id", "unknown"),
        "question": item.get("question", ""),
        "gt_answer": item.get("gt_answer"),
        "images": images,
        "system_prompt": system_prompt,
        "prompt": user_content,
        "response": grounded_output,
        "conversations": [
            {
                "role": "<|User|>",
                "content": user_content,
                "images": images,
            },
            {
                "role": "<|Assistant|>",
                "content": grounded_output,
            },
        ],
    }


def convert_prompt_file_to_deepseek_records(
    input_file: str,
    output_file: str,
    image_root: str = ".",
    system_prompt: str = "",
) -> str:
    """Convert a MindCube prompt JSONL file into a DeepSeek SFT JSON file."""
    prompt_data = load_jsonl(input_file)
    converted = [
        format_prompt_item_for_deepseek(item, image_root=image_root, system_prompt=system_prompt)
        for item in prompt_data
    ]
    ensure_dir(os.path.dirname(output_file))
    save_json(converted, output_file)
    return output_file


def create_prompt_subset(
    input_file: str,
    output_file: str,
    limit: int,
    *,
    seed: int = 42,
    shuffle: bool = False,
) -> str:
    """Create a JSONL subset to keep local experiments short and repeatable."""
    data = load_jsonl(input_file)
    if shuffle:
        rng = random.Random(seed)
        data = data[:]
        rng.shuffle(data)
    subset = data[:limit]
    ensure_dir(os.path.dirname(output_file))
    save_jsonl(subset, output_file)
    return output_file


class DeepSeekPromptDataset:
    """Simple dataset wrapper that leaves heavy processing to the collator."""

    def __init__(self, items: Sequence[Dict[str, Any]]):
        self.items = list(items)

    @classmethod
    def from_jsonl(cls, input_file: str) -> "DeepSeekPromptDataset":
        return cls(load_jsonl(input_file))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.items[index]


def _load_pil_images(image_paths: Sequence[str]) -> List[Any]:
    from PIL import Image

    images: List[Any] = []
    for image_path in image_paths:
        pil_image = Image.open(image_path)
        images.append(pil_image.convert("RGB"))
    return images


class DeepSeekVL2Collator:
    """Convert MindCube prompt records into processor-ready DeepSeek batches."""

    def __init__(self, processor: Any, image_root: str = ".", system_prompt: str = ""):
        self.processor = processor
        self.image_root = image_root
        self.system_prompt = system_prompt

    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        prepared_samples = []

        for feature in features:
            record = feature
            if "conversations" not in record:
                record = format_prompt_item_for_deepseek(
                    feature,
                    image_root=self.image_root,
                    system_prompt=self.system_prompt,
                )

            pil_images = _load_pil_images(record["images"])
            prepared_samples.append(
                self.processor(
                    conversations=record["conversations"],
                    images=pil_images,
                    force_batchify=False,
                    inference_mode=False,
                    system_prompt=record.get("system_prompt", self.system_prompt),
                )
            )

        batch = self.processor.batchify(prepared_samples)
        return {
            "input_ids": batch.input_ids,
            "attention_mask": batch.attention_mask,
            "labels": batch.labels,
            "images": batch.images,
            "images_seq_mask": batch.images_seq_mask,
            "images_spatial_crop": batch.images_spatial_crop,
        }


def load_deepseek_processor_and_model(
    model_name: str,
    *,
    torch_dtype: Optional[str] = "bfloat16",
    device: Optional[str] = None,
    for_training: bool = False,
) -> tuple[Any, Any]:
    """Load the official DeepSeek-VL2 processor and model with lazy imports."""
    import torch
    from transformers import AutoModelForCausalLM

    from deepseek_vl2.models import DeepseekVLV2Processor

    processor = DeepseekVLV2Processor.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    if torch_dtype and hasattr(torch, torch_dtype):
        model = model.to(getattr(torch, torch_dtype))

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)
    model.config.use_cache = not for_training
    if for_training:
        model.train()
    else:
        model.eval()

    return processor, model


def freeze_module(module: Any) -> None:
    """Freeze all parameters inside a module."""
    for parameter in module.parameters():
        parameter.requires_grad = False


def discover_lora_target_modules(
    model: Any,
    *,
    include_projector: bool = True,
    include_language: bool = True,
    include_vision: bool = False,
) -> List[str]:
    """Find full module names for LoRA injection."""
    import torch.nn as nn

    targets: List[str] = []
    for module_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue

        if module_name.startswith("vision.") and not include_vision:
            continue

        if module_name.startswith("projector.") and include_projector:
            targets.append(module_name)
            continue

        if module_name.startswith("language.") and include_language:
            if module_name.split(".")[-1] in DEFAULT_LANGUAGE_LORA_SUFFIXES:
                targets.append(module_name)

    return sorted(set(targets))


def prepare_deepseek_lora_model(
    model: Any,
    *,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    include_projector: bool = True,
    freeze_vision: bool = True,
    gradient_checkpointing: bool = True,
) -> tuple[Any, List[str]]:
    """Attach LoRA adapters to DeepSeek language/projector layers."""
    from peft import LoraConfig, TaskType, get_peft_model

    if freeze_vision and hasattr(model, "vision"):
        freeze_module(model.vision)

    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
        except ValueError:
            gradient_checkpointing = False

    if hasattr(model, "enable_input_require_grads"):
        try:
            model.enable_input_require_grads()
        except NotImplementedError:
            pass

    target_modules = discover_lora_target_modules(
        model,
        include_projector=include_projector,
        include_language=True,
        include_vision=False,
    )
    if not target_modules:
        raise ValueError("No LoRA target modules were discovered for the DeepSeek model.")

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
    )

    peft_model = get_peft_model(model, lora_config)
    return peft_model, target_modules


def summarize_trainable_parameters(model: Any) -> Dict[str, int]:
    """Return trainable/total parameter counts for quick notebook sanity checks."""
    total = 0
    trainable = 0
    for parameter in model.parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
    return {
        "trainable": trainable,
        "total": total,
        "frozen": total - trainable,
    }


def estimate_training_steps(
    dataset_size: int,
    batch_size: int,
    gradient_accumulation_steps: int,
    epochs: float,
) -> Dict[str, int]:
    """Estimate optimizer steps for small local PEFT runs."""
    effective_batch = max(batch_size * gradient_accumulation_steps, 1)
    steps_per_epoch = max((dataset_size + effective_batch - 1) // effective_batch, 1)
    total_steps = max(int(steps_per_epoch * epochs), 1)
    return {
        "dataset_size": dataset_size,
        "effective_batch_size": effective_batch,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
    }


def is_valid_cogmap_payload(payload: Optional[Dict[str, Any]]) -> bool:
    """Check a minimal cognitive-map schema for reduced RL rewards."""
    if not isinstance(payload, dict):
        return False
    objects = payload.get("objects")
    views = payload.get("views")
    return isinstance(objects, list) and isinstance(views, list)


def score_mindcube_response(
    response_text: str,
    gt_answer: Optional[str],
    *,
    require_cogmap: bool = True,
    format_reward: float = 1.0,
    answer_reward: float = 5.0,
) -> Dict[str, Any]:
    """Score one response with the same coarse reward shape as the paper."""
    parsed_json = extract_json_from_text(response_text)
    valid_format = is_valid_cogmap_payload(parsed_json) if require_cogmap else bool(response_text.strip())
    extracted = extract_answer(response_text)
    correct = bool(gt_answer) and extracted == gt_answer

    reward = 0.0
    if valid_format:
        reward += format_reward
    if correct:
        reward += answer_reward

    return {
        "reward": reward,
        "valid_format": valid_format,
        "correct_answer": correct,
        "extracted_answer": extracted,
        "parsed_json": parsed_json,
    }


def score_mindcube_batch(
    responses: Sequence[str],
    gt_answers: Sequence[Optional[str]],
    *,
    require_cogmap: bool = True,
    format_reward: float = 1.0,
    answer_reward: float = 5.0,
) -> List[Dict[str, Any]]:
    """Score a batch of responses for small local RL experiments."""
    return [
        score_mindcube_response(
            response,
            gt_answer,
            require_cogmap=require_cogmap,
            format_reward=format_reward,
            answer_reward=answer_reward,
        )
        for response, gt_answer in zip(responses, gt_answers)
    ]


def pretty_print_json(data: Dict[str, Any]) -> str:
    """Return a JSON-formatted string for notebook display."""
    import json

    return json.dumps(data, indent=2)
