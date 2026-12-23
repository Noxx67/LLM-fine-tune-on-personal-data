import os

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["USE_FLAX"] = "0"  # installed jax is built for NumPy 1.x and crashes on import

import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

from config import ADAPTER_DIR, DATASET_PATH, MAX_LENGTH, MODEL_PATH


def add_generation_tags(template: str) -> str:
    """Wrap assistant replies in {% generation %} tags for assistant_only_loss.

    Qwen's stock template has no generation tags, so without this TRL would mark
    zero tokens as trainable. The rendered text stays byte-identical.
    """
    patches = [
        # Emit the assistant header without the content...
        ("'\\n</think>\\n\\n' + content }}", "'\\n</think>\\n\\n' }}"),
        ("{{- '<|im_start|>' + message.role + '\\n' + content }}",
         "{{- '<|im_start|>' + message.role + '\\n' }}"),
    ]
    for old, new in patches:
        if template.count(old) != 1:
            raise ValueError(f"Unexpected chat template, can't patch: {old!r}")
        template = template.replace(old, new)

    # ...then open the generation block right after that header if/else
    header_end = template.index("{{- '<|im_start|>' + message.role + '\\n' }}")
    header_end = template.index("{%- endif %}", header_end) + len("{%- endif %}")
    template = (
        template[:header_end]
        + "\n        {%- generation %}\n        {{- content }}"
        + template[header_end:]
    )

    # Close it at the end of the assistant branch (after tool calls and <|im_end|>)
    tool_branch = '{%- elif message.role == "tool" %}'
    if template.count(tool_branch) != 1:
        raise ValueError("Unexpected chat template, can't find the tool branch")
    return template.replace(tool_branch, "{%- endgeneration %}\n    " + tool_branch)


def main(dataset_path=DATASET_PATH, save=True, upcast_to_fp32=True, **overrides):
    """Train the adapter. Keyword overrides replace SFTConfig settings (used for benchmarks).

    upcast_to_fp32: peft's prepare_model_for_kbit_training casts every non-quantized
    weight to float32, including the 248k-token embedding (~2 GB on a 6 GB card).
    """
    # 1. Quantization Setup
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # 2. Load Tokenizer & Model
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        padding_side="right",
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Training-only template with generation tags; the original is restored
    # before saving so test.py / llama.cpp get the stock template.
    original_chat_template = tokenizer.chat_template
    tokenizer.chat_template = add_generation_tags(original_chat_template)

    # 3. Training Configuration (built first: it decides how the model is prepared)
    args = dict(
        output_dir=ADAPTER_DIR,
        # Benchmarked on the RTX 3060 6 GB: bs 8 x 2 peaks at ~5.9 GB with the CUDA
        # context (Windows then silently spills into system RAM), so 4 x 4 is the
        # safe choice: ~5.5 GB, 4.75 samples/s with flash-linear-attention installed
        # (1.55 without it). train_unsloth.py is still ~2.5x faster (11.7 samples/s).
        per_device_train_batch_size=4,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=4,  # effective batch size = 16
        train_sampling_strategy="group_by_length",  # less padding: ~16% faster
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        weight_decay=0.01,
        logging_steps=5,
        max_length=MAX_LENGTH,
        num_train_epochs=2,
        # Loss (and mean_token_accuracy) only on your replies, not on the
        # system prompt or the other person's messages.
        assistant_only_loss=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        gradient_checkpointing=True,
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        bf16=True,
        fp16=False,
        optim="adamw_torch_fused",
        remove_unused_columns=False,
        report_to="none",
    )
    args.update(overrides)
    sft_config = SFTConfig(**args)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
        trust_remote_code=True,
    )

    if not hasattr(model.config, "is_vlm"):
        model.config.is_vlm = False

    if upcast_to_fp32:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=sft_config.gradient_checkpointing
        )
    else:
        # Same preparation without casting the bf16 weights to float32
        for param in model.parameters():
            param.requires_grad = False
        if sft_config.gradient_checkpointing:
            model.enable_input_require_grads()

    # 4. LoRA Setup
    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # 5. Load Dataset
    raw = load_dataset("json", data_files={"train": dataset_path})["train"]

    # Drop samples longer than MAX_LENGTH instead of letting the trainer cut
    # them: a cut sample loses the end of the reply and its <|im_end|>, which
    # teaches the model to never stop (repetition loops).
    def fits(example):
        text = tokenizer.apply_chat_template(example["messages"], tokenize=False)
        n_tokens = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        return n_tokens <= MAX_LENGTH

    n_before = len(raw)
    raw = raw.filter(fits)
    print(f"Kept {len(raw)}/{n_before} samples (dropped {n_before - len(raw)} over {MAX_LENGTH} tokens)")

    # Hold out 5% to measure real overfitting (eval loss going up).
    split = raw.train_test_split(test_size=0.05, seed=42)

    # 6. Initialize Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        peft_config=peft_config,
        args=sft_config,
        processing_class=tokenizer,
    )

    print("Starting training execution...")
    trainer.train()

    # 7. Save (the best epoch by eval loss, thanks to load_best_model_at_end)
    if save:
        trainer.model.save_pretrained(sft_config.output_dir)
        tokenizer.chat_template = original_chat_template
        tokenizer.save_pretrained(sft_config.output_dir)
        print(f"Model adapters and tokenizer saved to {sft_config.output_dir}")
    return trainer


if __name__ == "__main__":
    main()
