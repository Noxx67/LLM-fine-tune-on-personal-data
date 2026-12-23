"""Merge the Unsloth adapter into a full 16-bit model folder for llama.cpp.

Run with the unsloth environment:  .\\.venv-unsloth\\Scripts\\python.exe merge_unsloth.py

The result keeps Qwen3.5's vision encoder, so llama.cpp's convert_hf_to_gguf.py
can make both the text GGUF and (with --mmproj) the image projector from it.
"""
import os

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["USE_FLAX"] = "0"

# Unsloth must be imported before transformers/torch-based libraries.
from unsloth import FastModel  # noqa: E402

import shutil  # noqa: E402

from config import MODEL_PATH  # noqa: E402
from config import MAX_LENGTH, UNSLOTH_ADAPTER_DIR, UNSLOTH_MERGED_DIR, UNSLOTH_LOAD_IN_4BIT  # noqa: E402

model, processor = FastModel.from_pretrained(
    model_name=UNSLOTH_ADAPTER_DIR,
    max_seq_length=MAX_LENGTH,
    load_in_4bit=UNSLOTH_LOAD_IN_4BIT,
)

# "merged_16bit" merges the LoRA into the original 16-bit base weights (not the
# 4-bit copy used for training), so no quality is lost to quantization here.
# Saving the processor also writes the tokenizer, chat template and image config.
model.save_pretrained_merged(UNSLOTH_MERGED_DIR, processor, save_method="merged_16bit")

# Fine-tuning doesn't change the tokenizer, so copy the base model's original
# tokenizer files over the re-saved ones: re-saved Qwen3.5 tokenizers have made
# llama.cpp's convert_hf_to_gguf.py fail with "BPE pre-tokenizer was not recognized".
for name in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja"]:
    src = os.path.join(MODEL_PATH, name)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(UNSLOTH_MERGED_DIR, name))

print(f"Merged {UNSLOTH_ADAPTER_DIR} into {UNSLOTH_MERGED_DIR}")
