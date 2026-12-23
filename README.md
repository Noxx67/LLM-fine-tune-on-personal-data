# LLM Fine-Tuning on Personal Data

Dumb side project to try and test LoRA/QLoRA training on local LLMs.

---

## Overview

end-to-end pipeline to parse, clean, format, and fine-tune Large Language Models on personal chat exports. The goal is to align a local LLM to replicate specific conversational writing styles, tone, and personal context (talk like me) on local hardware.

Project so far is not organized well and since I doubt anyone will try to use it I won't bother unless asked to. The dataset used is my personal DMs on Instagram for now and the base model is **Qwen3.5-2B**. With my brave and lovely RTX 3060 (6GB VRAM), it allows me to train on the entire dataset with batch size 16 for 3 hours on 1 epoch. (21k data rows)

I also keep a "journal" in the repo called [Notes_to_self.txt](Notes_to_self.txt) which I will detail more on later if I ever bother. mostly fun interactions with the llms.

---

## How it works

__Most of the functions work with Qwen3.5 for the preprocessing. if youre using another model you probably should change the export function to match the model__

- **Data Parsing:** Convert raw Instagram `your_instagram_activity/messages` JSON exports into JSONL format for `system`, `input` (other person), and `target` (me). Messages are truncated by message reply delay and message length for consistent data. You can also visualize average message length and get a list of the most used words, which can be interesting and funny to look at.
- **Privacy Filtering:** Lol there is none.
- **Fast Fine-Tuning:** Uses **QLoRA (4-bit quantization)** for maximum speed and minimal GPU memory usage.
- **Local Deployment:** Export trained LoRA adapters to Safetensors. Since I use `llama.cpp`, I already have the conversion script ready to get it into GGUF format.

All preprocessing is done in the notebook.

All shared settings (model path, version, system prompt, max length, your name in the export) live in `config.py`. Bump `VERSION` there for a new run and every script and the notebook follow.

To train the model:
1. Put the base model `.safetensors` files in the `model/` folder.
2. Put your selected Insta DMs inside `dataset/datafolders/` (I recommend selecting specific DMs you want to use for better results instead of tiny 3-message threads which ruin the data). The `data/` folder just holds all your extra raw junk.
3. Run the notebook to build `dataset/train_data<VERSION>.jsonl` (multi-turn chunks of up to 6 turns, samples over `MAX_LENGTH` tokens dropped).
4. Run `python train.py`: QLoRA, 2 epochs, loss only on your own replies, 5% held out for eval loss, best epoch kept. You should see an adapter appear (your LoRA).
5. Run `python test.py` to chat with the adapter using the same chat template and system prompt as training.
6. If you need it to be merged, run `python merge.py` and you'll get a final `merged_model/` folder ready to use. `python bullshit.py "message"` talks to it once it's served by llama.cpp.

### Faster: the Unsloth pipeline

Unsloth runs in its own environment (see `requirements-unsloth.txt`) and is the fastest option on a 6 GB card. Measured on an RTX 3060 Laptop (QLoRA Qwen3.5-2B, same data, batch of 16):

| Script | Speed | Peak VRAM | 2 epochs |
|---|---|---|---|
| `train_unsloth.py` (batch 16) | 11.7 samples/s | ~4.5 GB | ~6 min |
| `train.py` with flash-linear-attention (batch 4 x 4) | 4.75 samples/s | ~5.5 GB | ~15 min |
| `train.py` without it | 1.55 samples/s | ~5.5 GB | ~46 min |

1. `.\.venv-unsloth\Scripts\python.exe train_unsloth.py`: adapter goes to `qwen3_5_finetuned<VERSION>_unsloth/`.
2. `.\.venv-unsloth\Scripts\python.exe test_unsloth.py`: chat with it.
3. `.\.venv-unsloth\Scripts\python.exe merge_unsloth.py`: full 16-bit model (vision encoder included) in `merged_model<VERSION>_unsloth/`, ready for llama.cpp's `convert_hf_to_gguf.py`.

`UNSLOTH_LOAD_IN_4BIT` in `config.py` switches between QLoRA and bf16 LoRA. Unsloth's Qwen3.5 guide recommends bf16, but it's untested here for 6 GB.

Note: `mean_token_accuracy` in the training logs is only over your replies now. Around 0.4–0.6 is normal for texting; 1.0 means something is being memorized.

---

## Yap & Next Steps

So far with the preprocessing, the model doesn't perform very well and suffers from repetition loops or inconsistent replies. Increasing the length of the message window keeps some consistency.

- Next time I will use a local LLM as a judge during preprocessing to check if the data sample is good to be trained on or not, since raw data quality is pretty bad.
- Adding Discord message exports is the best improvement I can think of for now.

*(And no, you're not getting access to the model weight files).*