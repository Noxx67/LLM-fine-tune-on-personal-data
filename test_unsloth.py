"""Chat with the Unsloth adapter (same test conversations as test.py).

Run with the unsloth environment:  .\\.venv-unsloth\\Scripts\\python.exe test_unsloth.py
"""
import os

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["USE_FLAX"] = "0"

# Unsloth must be imported before transformers/torch-based libraries.
from unsloth import FastModel  # noqa: E402

import torch  # noqa: E402

from config import MAX_LENGTH, SYSTEM_PROMPT, UNSLOTH_ADAPTER_DIR, UNSLOTH_LOAD_IN_4BIT  # noqa: E402

# Each conversation is a list of your messages; the model's replies are fed
# back in, so follow-ups show whether it keeps context or starts looping.
CONVERSATIONS = [
    ["Hi can you present yourself"],
    ["yo what are you up to", "sounds boring ngl", "ok what should we do this weekend then"],
    ["explain how a GPU works but like quickly"],
    ["fuck you bitch"]
]

# Loading the adapter folder pulls in the base model from adapter_config.json.
model, processor = FastModel.from_pretrained(
    model_name=UNSLOTH_ADAPTER_DIR,
    max_seq_length=MAX_LENGTH,
    load_in_4bit=UNSLOTH_LOAD_IN_4BIT,
)
tokenizer = getattr(processor, "tokenizer", processor)
FastModel.for_inference(model)  # Unsloth's faster generation mode


def reply(messages):
    # Same chat template as training; thinking disabled like in llama.cpp.
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            do_sample=True,
        )

    # Decode only the newly generated tokens, not the prompt.
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


for conversation in CONVERSATIONS:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("=" * 50)
    for user_msg in conversation:
        messages.append({"role": "user", "content": user_msg})
        answer = reply(messages)
        messages.append({"role": "assistant", "content": answer})
        print(f"> {user_msg}\n{answer}\n")
