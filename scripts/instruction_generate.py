"""
Generate model responses for each instruction on the test set and save to JSON.
Run from project root pq: python scripts/instruction_generate.py
Run instruction_finetune first or have instruction-data.json and fine-tuned model ready.
"""
import os
import sys
import json
import tiktoken
import torch
from tqdm import tqdm

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.tokenizer import text_to_token_ids, token_ids_to_text
from core.load_gpt import GPTModel, load_weights_into_gpt, generate, model_configs
from core.gpt_download import download_and_load_gpt2
from data.instruction import (
    download_and_load_file,
    format_input,
    split_instruction_data,
)


def main():
    data_dir = os.path.join(_ROOT, "instruction_fine_tuning")
    file_path = os.path.join(data_dir, "instruction-data.json")
    url = (
        "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch"
        "/main/ch07/01_main-chapter-code/instruction-data.json"
    )
    data = download_and_load_file(file_path, url)
    _, _, test_data = split_instruction_data(data)

    tokenizer = tiktoken.get_encoding("gpt2")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    BASE_CONFIG = {
        "vocab_size": 50257,
        "context_length": 1024,
        "drop_rate": 0.0,
        "qkv_bias": True
    }
    CHOOSE_MODEL = "gpt2-medium (355M)"
    BASE_CONFIG.update(model_configs[CHOOSE_MODEL])
    model_size = CHOOSE_MODEL.split(" ")[-1].lstrip("(").rstrip(")")
    models_dir = os.path.join(_ROOT, "gpt2")
    settings, params = download_and_load_gpt2(
        model_size=model_size,
        models_dir=models_dir,
    )
    model = GPTModel(BASE_CONFIG)
    load_weights_into_gpt(model, params)
    model.eval()
    model.to(device)

    for i, entry in tqdm(enumerate(test_data), total=len(test_data)):
        input_text = format_input(entry)
        token_ids = generate(
            model=model,
            idx=text_to_token_ids(input_text, tokenizer).to(device),
            max_new_tokens=256,
            context_size=BASE_CONFIG["context_length"],
            eos_id=50256
        )
        generated_text = token_ids_to_text(token_ids, tokenizer)
        response_text = (
            generated_text[len(input_text):]
            .replace("### Response:", "")
            .strip()
        )
        test_data[i]["model_response"] = response_text

    out_path = os.path.join(data_dir, "instruction-data-with-response.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(test_data, f, indent=4, ensure_ascii=False)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
