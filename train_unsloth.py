"""Same training as train.py, but with Unsloth's faster QLoRA kernels.

Run it from a separate environment that has unsloth installed: unsloth pins its own
transformers version, which can conflict with the one train.py uses.
The data, length filter, eval split and output layout match train.py, so the
results of the two scripts can be compared directly.
"""
import os

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["USE_FLAX"] = "0"  # installed jax is built for NumPy 1.x and crashes on import

# Unsloth must be imported before transformers/trl/peft so its patches apply.
from unsloth import FastModel  # noqa: E402
from unsloth.chat_templates import train_on_responses_only  # noqa: E402

from datasets import load_dataset  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

from config import DATASET_PATH, MAX_LENGTH, MODEL_PATH, UNSLOTH_ADAPTER_DIR, UNSLOTH_LOAD_IN_4BIT  # noqa: E402

OUTPUT_DIR = UNSLOTH_ADAPTER_DIR


def main(dataset_path=DATASET_PATH, save=True, gradient_checkpointing="unsloth", **overrides):
    """Train the adapter. Keyword overrides replace SFTConfig settings (used for benchmarks).

    gradient_checkpointing: "unsloth" (offloads activations to RAM), True, or False.
    """
    # 1. Load the 4-bit model through Unsloth (FastModel handles Qwen3.5, which is
    #    stored as a vision-language model; only the language layers get LoRA).
    model, processor = FastModel.from_pretrained(
        model_name=MODEL_PATH,
        max_seq_length=MAX_LENGTH,
        load_in_4bit=UNSLOTH_LOAD_IN_4BIT,
        full_finetuning=False,
    )
    # For multimodal checkpoints Unsloth returns a processor; we only need its tokenizer.
    tokenizer = getattr(processor, "tokenizer", processor)

    # 2. LoRA on the language model only. lora_dropout=0 keeps Unsloth's fast path.
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=8,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing=gradient_checkpointing,  # "unsloth" offloads activations
        random_state=42,
    )

    # 3. Load the dataset and drop samples longer than MAX_LENGTH (a cut sample
    #    loses the end of the reply and its <|im_end|>).
    raw = load_dataset("json", data_files={"train": dataset_path})["train"]

    def fits(example):
        text = tokenizer.apply_chat_template(example["messages"], tokenize=False)
        return len(tokenizer(text, add_special_tokens=False)["input_ids"]) <= MAX_LENGTH

    n_before = len(raw)
    raw = raw.filter(fits)
    print(f"Kept {len(raw)}/{n_before} samples (dropped {n_before - len(raw)} over {MAX_LENGTH} tokens)")

    # Render the chat template once up front so the trainer sees plain text.
    raw = raw.map(
        lambda ex: {"text": tokenizer.apply_chat_template(ex["messages"], tokenize=False)},
        remove_columns=raw.column_names,
    )
    split = raw.train_test_split(test_size=0.05, seed=42)

    # 4. Training configuration (same values as train.py)
    args = dict(
        output_dir=OUTPUT_DIR,
        dataset_text_field="text",
        # Benchmarked on the RTX 3060 6 GB: 11.7 samples/s, 4.45 GB peak incl. CUDA
        # context on the longest batch (bs 8 x 2: 10.9 samples/s, 4.06 GB).
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=1,  # effective batch size = 16
        train_sampling_strategy="group_by_length",  # less padding per batch
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        weight_decay=0.01,
        logging_steps=5,
        max_length=MAX_LENGTH,
        num_train_epochs=2,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        dataloader_num_workers=0,
        bf16=True,
        fp16=False,
        optim="adamw_8bit",
        report_to="none",
        seed=42,
    )
    args.update(overrides)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        args=SFTConfig(**args),
    )

    # 5. Loss only on your replies: everything before each "<|im_start|>assistant\n"
    #    (system prompt, the other person's turns) is masked out.
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    print("Starting Unsloth training...")
    trainer.train()

    if save:
        model.save_pretrained(args["output_dir"])
        tokenizer.save_pretrained(args["output_dir"])
        print(f"Model adapters and tokenizer saved to {args['output_dir']}")
    return trainer


if __name__ == "__main__":
    main()
