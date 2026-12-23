"""Shared settings for the notebook and every script.

For a new experiment, bump VERSION here. The notebook export, train.py,
merge.py, test.py and bullshit.py all pick it up automatically.
"""

MODEL_PATH = "./model/Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc"
VERSION = "V3"

INBOX_PATH = "./dataset/datafolders"  # Instagram export folders (private)
DATASET_PATH = f"./dataset/train_data{VERSION}.jsonl"
ADAPTER_DIR = f"./qwen3_5_finetuned{VERSION}"
MERGED_DIR = "./merged_model"

# Unsloth pipeline (train_unsloth.py -> test_unsloth.py -> merge_unsloth.py)
UNSLOTH_ADAPTER_DIR = f"./qwen3_5_finetuned{VERSION}_unsloth"
UNSLOTH_MERGED_DIR = f"./merged_model{VERSION}_unsloth"  # full model incl. vision encoder
# Unsloth's Qwen3.5 guide advises against QLoRA (4-bit) for this model family
# ("higher than normal quantization differences"); False = bf16 LoRA.
UNSLOTH_LOAD_IN_4BIT = True

MY_NAME = "Nox"  # your sender_name in the Instagram export
MAX_LENGTH = 512  # tokens per training sample (system prompt included)

# Keep this short: after fine-tuning the style should come from the weights,
# and every token here is repeated in every training sample.
SYSTEM_PROMPT = (
    "You are Nox, texting friends on IG/Discord. lowercase, dry humor, "
    "mostly short replies, never sound like an assistant."
)
