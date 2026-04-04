"""
Training module for MindCube.

Handles data format conversion for different model training formats
and provides training utilities.
"""

from .data_formatters import (
    DeepSeekVL2DataFormatter,
    ModelDataFormatter,
    QwenDataFormatter,
    get_formatter,
    list_supported_models,
    convert_prompts_to_sft_format
)
from .deepseek_workflow import (
    DeepSeekEnvironmentStatus,
    DeepSeekPromptDataset,
    DeepSeekRLPrototypeConfig,
    DeepSeekSFTConfig,
    DeepSeekVL2Collator,
    convert_prompt_file_to_deepseek_records,
    create_prompt_subset,
    discover_lora_target_modules,
    estimate_training_steps,
    format_environment_status,
    format_prompt_item_for_deepseek,
    inspect_windows_deepseek_environment,
    load_deepseek_processor_and_model,
    pretty_print_json,
    prepare_deepseek_lora_model,
    score_mindcube_batch,
    score_mindcube_response,
    summarize_trainable_parameters,
)

__all__ = [
    'DeepSeekEnvironmentStatus',
    'DeepSeekPromptDataset',
    'DeepSeekRLPrototypeConfig',
    'DeepSeekSFTConfig',
    'DeepSeekVL2Collator',
    'DeepSeekVL2DataFormatter',
    'ModelDataFormatter',
    'QwenDataFormatter',
    'convert_prompt_file_to_deepseek_records',
    'create_prompt_subset',
    'discover_lora_target_modules',
    'estimate_training_steps',
    'get_formatter',
    'list_supported_models',
    'convert_prompts_to_sft_format',
    'format_environment_status',
    'format_prompt_item_for_deepseek',
    'inspect_windows_deepseek_environment',
    'load_deepseek_processor_and_model',
    'pretty_print_json',
    'prepare_deepseek_lora_model',
    'score_mindcube_batch',
    'score_mindcube_response',
    'summarize_trainable_parameters',
] 
