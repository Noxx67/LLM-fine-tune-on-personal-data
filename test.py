import os

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["USE_FLAX"] = "0"  # installed jax is built for NumPy 1.x and crashes on import

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import ADAPTER_DIR, MODEL_PATH, SYSTEM_PROMPT

# Each conversation is a list of your messages; the model's replies are fed
# back in, so follow-ups show whether it keeps context or starts looping.
CONVERSATIONS = [
    ["Hi can you present yourself"],
    ["yo what are you up to", "sounds boring ngl", "ok what should we do this weekend then"],
    ["explain how a GPU works but like quickly"],
]

# 1. Load tokenizer (saved with the adapter) and base model
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, torch_dtype=torch.bfloat16, device_map="auto"
)

# 2. Attach LoRA adapter
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
model.eval()


def reply(messages):
    # Same chat template as training; thinking disabled like in llama.cpp.
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)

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


# 3. Run the test conversations
for conversation in CONVERSATIONS:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("=" * 50)
    for user_msg in conversation:
        messages.append({"role": "user", "content": user_msg})
        answer = reply(messages)
        messages.append({"role": "assistant", "content": answer})
        print(f"> {user_msg}\n{answer}\n")
