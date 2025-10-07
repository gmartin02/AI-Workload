from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
)

import time
import argparse
import torch

try:
    from transformers.models.mamba import MambaForCausalLM
except ImportError:
    MambaForCausalLM = None

try:
    from rwkv.model import RWKV
except ImportError:
    RWKV = None


def load_model(model_name, device):
    print(f"\nLoading model: {model_name}")
    config = AutoConfig.from_pretrained(model_name)
    model_type = config.model_type.lower()
    print(f"Model type detected: {model_type}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if getattr(config, "is_encoder_decoder", False):
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    elif model_type == "mamba":
        if MambaForCausalLM is None:
            raise ImportError("Install Mamba: pip install transformers[state-space]")
        model = MambaForCausalLM.from_pretrained(model_name)

    elif model_type == "rwkv":
        if RWKV is None:
            raise ImportError("Install RWKV: https://github.com/BlinkDL/RWKV-LM")
        model = RWKV.from_pretrained(model_name)

    else:
        model = AutoModelForCausalLM.from_pretrained(model_name)

    model.to(device)
    return tokenizer, model, config


def run_inference(model, tokenizer, config, prompt, device):
    model_type = config.model_type.lower()
    
    if prompt is None:
        if getattr(config, "is_encoder_decoder", False):
            prompt = "Translate English to French: Hello, how are you?"

        elif model_type in ["mamba", "rwkv"]:
            prompt = "Once upon a time,"

        else:
            prompt = "The sky is"

    print(f"\nUsing prompt: {prompt}")
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    start_time = time.time()
    output = model.generate(**inputs, max_new_tokens=512, pad_token_id=tokenizer.eos_token_id)
    end_time = time.time()

    decoded = tokenizer.decode(output[0], skip_special_tokens=True)
    print("\nOutput:", decoded)
    print(f"Inference Time: {end_time - start_time:.2f} seconds")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Hugging Face model ID (e.g. 'gpt2', 'state-spaces/mamba-130m')")
    parser.add_argument("--prompt", type=str, default=None, help="Optional custom prompt")
    parser.add_argument("--device", type=str, choices=["cpu", "cuda"], required=True, help="Device to use")
    args = parser.parse_args()

    tokenizer, model, config = load_model(args.model, args.device)
    run_inference(model, tokenizer, config, args.prompt, args.device)
    del model
    if args.device == "cuda":
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
