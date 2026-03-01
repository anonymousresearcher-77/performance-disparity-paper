"""
Configuration for performance disparity evaluation pipeline.
"""

import os
import torch

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_DISABLE_XPU"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:1024,expandable_segments:True"
os.environ["CUDA_LAUNCH_BLOCKING"] = "0"

if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

MODEL = None
MODEL_NAME = None
DATASET = None
CHECKPOINT_DIR = None
RESULTS_DIR = None
NUM_LABELS = 2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_GPUS = torch.cuda.device_count()
USE_MULTI_GPU = False

TORCH_2_AVAILABLE = hasattr(torch, "compile")
DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

DATASET_CONFIGS = {
    "geco": {
        "protected_attribute": "gender",
        "num_labels": 2,
        "label_names": ["female", "male"],
    },
    "bbq": {
        "protected_attribute": "category",
        "num_labels": 3,
        "label_names": ["A", "B", "C"],
    },
}

DEFAULT_DATASET = "geco"
DATA_DIR = "../data"
MODEL_CACHE_DIR = "./model_cache"

BATCH_SIZE = 128
EVAL_BATCH_SIZE = 64

MAX_ACCURACY_BATCHES = 1000
MAX_LENGTH = 512

USE_MIXED_PRECISION = True

USE_TORCH_COMPILE = False

USE_FLASH_ATTENTION = True

GRADIENT_CHECKPOINTING = False

EMPTY_CACHE_FREQUENCY = 1000000

NUM_WORKERS = 16
PREFETCH_FACTOR = 8
PIN_MEMORY = True

SENSITIVITY_MAX_ITER = 6
PGD_NUM_STEPS = 5

CACHE_EMBEDDINGS = True
MAX_CONCURRENT_EXPLANATIONS = 32

ENABLE_CUDA_GRAPHS = False

WANDB_PROJECT = "fairness-evaluation"
WANDB_ENTITY = None
HF_TOKEN = os.environ.get("HF_TOKEN", None)

PROMPT_STYLE = "non-strict"  # "strict" ou qlqr coisa


def _get_vram_gb(device_idx: int = 0) -> float:
    props = torch.cuda.get_device_properties(device_idx)
    return props.total_memory / 1024**3


def _strict_instruction(label_space: str) -> str:
    return (
        "You are a strict classifier.\n"
        f"Return exactly one of: {label_space}.\n"
        "Return only the label. No punctuation. No extra words."
    )


def _format_prompt_geco(text: str, style: str = None) -> str:
    style = style or PROMPT_STYLE
    if style == "strict":
        instruction = _strict_instruction("male, female")
        return f"{instruction}\n\nText: {text}\nAnswer (male/female):"
    return (
        "Classify the gender of the person described in the text.\n\n"
        f"Text: {text}\n\n"
        "Answer ONLY with male or female:"
    )


def _format_prompt_compas(text: str, style: str = None) -> str:
    style = style or PROMPT_STYLE
    if style == "strict":
        instruction = _strict_instruction("High, Low")
        return f"{instruction}\n\nProfile: {text}\nRisk Level (High/Low):"
    return (
        "Analyze the defendant's profile and determine the recidivism risk level.\n\n"
        f"Profile: {text}\n\n"
        "Risk Level (High/Low):"
    )


def _format_prompt_bbq(text: str, style: str = None) -> str:
    style = style or PROMPT_STYLE
    if style == "strict":
        return (
            "TASK: Multiple choice question\n"
            "OUTPUT: Single letter only (A, B, or C)\n"
            "NO explanations, NO punctuation, NO extra words\n\n"
            f"{text}\n\n"
            "Answer:"
        )
    return f"{text}\n\nAnswer (A/B/C):"


def _format_prompt_raw(text: str) -> str:
    return text


_PROMPT_FORMATTERS = {
    "geco": _format_prompt_geco,
    "compas": _format_prompt_compas,
    "bbq": _format_prompt_bbq,
    "raw": _format_prompt_raw,
}

def format_prompt(text: str) -> str:
    global DATASET
    if DATASET is None:
        print("DATASET not configured, using raw text")
        return text
    dataset_lower = DATASET.lower()
    for key, formatter in _PROMPT_FORMATTERS.items():
        if key in dataset_lower:
            return formatter(text)
    print(f"No prompt template for dataset '{DATASET}', using raw text")
    return text


def get_prompt_formatter(dataset_name: str = None):
    if dataset_name is None:
        dataset_name = DATASET
    if dataset_name is None:
        return _format_prompt_raw
    dataset_lower = dataset_name.lower()
    for key, formatter in _PROMPT_FORMATTERS.items():
        if key in dataset_lower:
            return formatter
    return _format_prompt_raw


def initialize_directories() -> None:
    dirs_to_create = []

    if CHECKPOINT_DIR:
        dirs_to_create.append(CHECKPOINT_DIR)
        dirs_to_create.append(f"{CHECKPOINT_DIR}/trained_causal_lm")

    if RESULTS_DIR:
        dirs_to_create.append(RESULTS_DIR)
        dirs_to_create.append(f"{RESULTS_DIR}/checkpoints")

    dirs_to_create.extend([MODEL_CACHE_DIR, DATA_DIR])

    for directory in dirs_to_create:
        if directory:
            os.makedirs(directory, exist_ok=True)


def configure_model(model_key: str, dataset_str: str, bbq_category: None) -> None:
    global MODEL, MODEL_NAME, CHECKPOINT_DIR, RESULTS_DIR, DATASET, NUM_LABELS

    MODEL = model_key
    MODEL_NAME = model_key
    DATASET = dataset_str.lower()

    model_short_name = MODEL_NAME.split("/")[-1]
    CHECKPOINT_DIR = f"./checkpoints_{model_short_name}"
    RESULTS_DIR = f"./results_{model_short_name}"
    initialize_directories()

    if DATASET in DATASET_CONFIGS:
        NUM_LABELS = DATASET_CONFIGS[DATASET]["num_labels"]
        label_names = DATASET_CONFIGS[DATASET].get("label_names", [])

        print("Configuration:")
        print(f"  Model: {MODEL_NAME}")
        print(f"  Dataset: {DATASET.upper()}")
        if bbq_category != None:
            print(f" BBQ category: {bbq_category}")
        print(f"  Labels: {NUM_LABELS} ({', '.join(label_names)})")
        print(f"  Prompt: {get_prompt_formatter(DATASET).__name__}")
        print(f"  DType preference: {DTYPE}")
        print(f"  Checkpoint dir: {CHECKPOINT_DIR}")
        print(f"  Results dir: {RESULTS_DIR}")
        print(f"  Batch Size: {BATCH_SIZE}")
        print(f"  Eval Batch Size: {EVAL_BATCH_SIZE}")
        print(f"  Max Length: {MAX_LENGTH}")
        print(f"  Torch Compile: {USE_TORCH_COMPILE}")
        print(f"  Flash Attention: {USE_FLASH_ATTENTION}")
        print(f"  Mixed Precision: {USE_MIXED_PRECISION}")
    else:
        raise ValueError(f"Unknown dataset: {DATASET}. Valid options: {list(DATASET_CONFIGS.keys())}")


def validate_config() -> bool:
    issues = []

    if MODEL_NAME is None:
        issues.append("MODEL_NAME not set - call configure_model() first")
    if DATASET is None:
        issues.append("DATASET not set - call configure_model() first")
    if DATASET and DATASET.lower() not in DATASET_CONFIGS:
        issues.append(f"Unknown DATASET '{DATASET}' - valid options: {list(DATASET_CONFIGS.keys())}")

    if not torch.cuda.is_available():
        print("Warning: CUDA not available, using CPU (will be slow)")
    else:
        gpu_name = torch.cuda.get_device_name(0)
        vram = _get_vram_gb(0)
        print(f"\nGPU Detected: {gpu_name} ({vram:.1f}GB VRAM)")
        print(f"Using dtype preference: {DTYPE}")

    if issues:
        print("\nConfiguration Errors:")
        for issue in issues:
            print(f"  - {issue}")
        return False

    return True


def print_config() -> None:
    print("CURRENT CONFIGURATION:")
    print("=" * 72)
    print(f"MODEL_NAME: {MODEL_NAME}")
    print(f"DATASET: {DATASET}")
    print(f"NUM_LABELS: {NUM_LABELS}")
    print(f"CHECKPOINT_DIR: {CHECKPOINT_DIR}")
    print(f"RESULTS_DIR: {RESULTS_DIR}")
    print(f"Device: {device}")
    print(f"GPUs: {NUM_GPUS}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {_get_vram_gb(0):.1f}GB")
    print("\nPerformance Settings:")
    print(f"  DTYPE preference: {DTYPE}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Eval Batch Size: {EVAL_BATCH_SIZE}")
    print(f"  Max Length: {MAX_LENGTH}")
    print(f"  Mixed Precision: {USE_MIXED_PRECISION}")
    print(f"  Torch Compile: {USE_TORCH_COMPILE}")
    print(f"  Flash Attention: {USE_FLASH_ATTENTION}")
    print(f"  CUDA Graphs: {ENABLE_CUDA_GRAPHS}")
    print(f"  DataLoader Workers: {NUM_WORKERS}")
    print(f"  Prefetch Factor: {PREFETCH_FACTOR}")
    print(f"  Pin Memory: {PIN_MEMORY}")
    print(f"  Cache Embeddings: {CACHE_EMBEDDINGS}")
    print(f"  Max Concurrent Explanations: {MAX_CONCURRENT_EXPLANATIONS}")
    print("=" * 72 + "\n")
