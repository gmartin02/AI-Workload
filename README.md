# LLM CLI

A tiny, framework-free command-line runner for Hugging Face models.  
Give it a model ID, an optional prompt, and a device (`cpu`/`cuda`), and it will:

- auto-detect the model type (causal LM vs. seq2seq, plus Mamba),
- load the correct architecture,
- run `.generate(...)`,
- print the decoded output and total inference time.

> Script: `llm_cli.py`

## Contents

- [Requirements](#requirements)  
- [Quick Start](#quick-start)  
- [Usage](#usage)  
- [Examples](#examples)  
- [Supported Model Types](#supported-model-types)  
- [Troubleshooting](#troubleshooting)  
- [Notes & Tips](#notes--tips)  

---

## Requirements

- Python 3.9+ (recommended)
- [PyTorch](https://pytorch.org/) (CPU or CUDA build)
- `transformers`
- (Optional) Mamba support via `transformers[state-space]`

You can manage dependencies with `requirements.txt` (see below).

---

## Quick Start

### Linux / macOS

#### 1) Create & activate a virtual environment
```bash
python3 -m venv pyenv
source pyenv/bin/activate
```

#### 2) Install dependencies
```bash
pip3 install -r requirements.txt
```
> If an error is thrown during the installation of dependencies, run the script and manually install necessary modules.

> Example: `pip3 install torch` or `pip3 install transformers`

#### 3) Run the script
```bash
python3 llm_cli.py --model gpt2 --device cpu
```

### Windows (PowerShell)

> 💡 **Windows users:** Most steps are identical to Linux, with slight differences in activation and Python command names.

#### 1) Create and activate a virtual environment
PowerShell:
```powershell
py -m venv pyenv
.\pyenv\Scripts\Activate.ps1
```

Command Prompt (CMD):
```cmd
py -m venv pyenv
pyenv\Scripts\activate.bat
```

#### If the `py` command **does not** work
Some installs don’t include the Python Launcher (`py`). Use one of these instead:

PowerShell (or CMD) using `python`:
```powershell
python -m venv pyenv
.\pyenv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python llm_cli.py --model gpt2 --device cpu
```

Or call the interpreter inside the venv directly (always works):
```powershell
python -m venv pyenv
.\pyenv\Scripts\Activate.ps1
.\pyenv\Scripts\python.exe -m pip install -r requirements.txt
.\pyenv\Scripts\python.exe llm_cli.py --model gpt2 --device cpu
```

> To see what Python(s) Windows knows about, try:
> ```powershell
> where python
> ```
> If present, the launcher shows all installs:
> ```powershell
> py -0p
> ```

#### 2) Install dependencies
```powershell
pip install -r requirements.txt
```
> If `pip` points to a different Python, use `python -m pip ...` or the venv’s `.\pyenv\Scripts\python.exe -m pip ...`

#### 3) Run the script
```powershell
py llm_cli.py --model gpt2 --device cpu
```
> Alternatives:
> - `python llm_cli.py --model gpt2 --device cpu`
> - `.\pyenv\Scripts\python.exe llm_cli.py --model gpt2 --device cpu`

#### ⚠️ If PowerShell blocks activation scripts
You may see a policy error when running `Activate.ps1`. Allow scripts **for this session only**:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\pyenv\Scripts\Activate.ps1
```

---

## Usage

```bash
python llm_cli.py --model <HF_MODEL_ID> --device <cpu|cuda> [--prompt "Your prompt"]
```

**Arguments**

- `--model` (str, required): A Hugging Face model ID (e.g., `gpt2`, `google/flan-t5-small`, `state-spaces/mamba-130m`).
- `--device` (str, required): `cpu` or `cuda`.
- `--prompt` (str, optional): Custom prompt. If omitted, the script picks a sensible default based on model type.

**What the script does**

1. Loads config via `AutoConfig.from_pretrained(...)` and detects:
   - encoder-decoder (`is_encoder_decoder` → Seq2Seq),
   - `model_type` (e.g., `gpt2`, `t5`, `mamba`, etc.).
2. Instantiates the correct model class:
   - `AutoModelForSeq2SeqLM` for encoder-decoder,
   - `MambaForCausalLM` for `model_type == "mamba"`,
   - otherwise `AutoModelForCausalLM`.
3. Tokenizes your prompt, runs `model.generate(max_new_tokens=512, pad_token_id=tokenizer.eos_token_id)`, decodes, and prints inference time.

---

## Examples

### 1) Tiny causal LM on CPU
```bash
python llm_cli.py --model gpt2 --device cpu
```

### 2) Causal LM with a custom prompt on GPU
```bash
python llm_cli.py --model gpt2 --device cuda --prompt "Write a haiku about autumn skies."
```

### 3) Seq2Seq (e.g., T5) translation
```bash
python llm_cli.py --model google/flan-t5-small --device cpu   --prompt "Translate English to French: Hello, how are you?"
```

### 4) Mamba (state-space) models
> Requires the extra: `pip install "transformers[state-space]"`
```bash
python llm_cli.py --model state-spaces/mamba-130m --device cuda   --prompt "Once upon a time,"
```

---

## Supported Model Types

The script handles these automatically:

- **Encoder–Decoder (Seq2Seq)**: e.g., T5/FLAN-T5, BART, etc. → `AutoModelForSeq2SeqLM`  
  Default prompt if none provided: _“Translate English to French: Hello, how are you?”_

- **Mamba (State-Space)**: `model_type == "mamba"` → `MambaForCausalLM`  
  Requires `pip install "transformers[state-space]"`.  
  Default prompt: _“Once upon a time,”_

- **Causal LM (default)**: e.g., GPT-2, LLaMA-like causal models on HF → `AutoModelForCausalLM`  
  Default prompt: _“The sky is”_

---

## `requirements.txt` (example)

If you don’t have one yet, start with something like:

```
torch          # install the correct CPU/CUDA build from pytorch.org if needed
transformers>=4.41
accelerate     # optional but often helpful for HF models
sentencepiece  # needed for many seq2seq/tokenizers (e.g., T5)
```

> For Mamba support add:
> ```
> transformers[state-space]
> ```

---

## Troubleshooting

- **`ModuleNotFoundError: No module named 'transformers.models.mamba'`**  
  Install the extra:  
  ```bash
  pip install "transformers[state-space]"
  ```

- **CUDA not used / “GPU not available”**  
  Ensure you installed the CUDA build of PyTorch appropriate for your driver:  
  ```bash
  python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
  ```
  If `False`, reinstall PyTorch with the correct CUDA version.

- **`RuntimeError: CUDA out of memory`**  
  Try CPU, a smaller model, fewer `max_new_tokens`, or close other GPU apps.

- **Tokenizer pad token warnings**  
  The script uses `pad_token_id=tokenizer.eos_token_id` during generation.  
  If your tokenizer has a real pad token, set it in your prompt or adjust the script.

- **Slow first run**  
  HF models download on first use. Subsequent runs are faster due to caching (`~/.cache/huggingface`).

---

## Notes & Tips

- For faster loads on repeated runs, keep the same virtualenv and let HF cache weights locally.
- You can tweak `max_new_tokens` in the script to control generation length.
- After CUDA runs, the script calls `torch.cuda.empty_cache()` to free memory.
- If you plan to benchmark, consider pinning versions in `requirements.txt` for reproducibility.

---

Happy hacking! 🚀
