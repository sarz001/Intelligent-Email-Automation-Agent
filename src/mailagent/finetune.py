"""Fine-tune Phi-3-mini with QLoRA on both tasks (classification + extraction).

Same recipe as v1: 4-bit NF4 base model, LoRA r=16 / alpha=32 on all linear layers,
6 epochs, lr 2e-4. The system prompt tells the model which task to do.
Needs a GPU (a free Colab or Kaggle T4 is enough).
"""
import json

from . import prompts


def format_example(sample: dict) -> str:
    response = sample["response"]
    system = prompts.EXTRACTION_SYSTEM if response.strip().startswith("{") else prompts.CLASSIFICATION_SYSTEM
    return f"<|system|>\n{system}<|end|>\n<|user|>\n{sample['text']}<|end|>\n<|assistant|>\n{response}<|end|>"


def run(settings, dataset_path: str = "data/train.jsonl", epochs: int = 6):
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
    from trl import SFTTrainer

    dataset = load_dataset("json", data_files=dataset_path, split="train")
    tok = AutoTokenizer.from_pretrained(settings.base_model, trust_remote_code=True)
    tok.pad_token, tok.padding_side = tok.eos_token, "right"
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(settings.base_model, quantization_config=quant,
                                                 device_map="auto", trust_remote_code=True)
    model.config.use_cache = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM", target_modules="all-linear")
    args = TrainingArguments(output_dir="./results", num_train_epochs=epochs, per_device_train_batch_size=1,
                             gradient_accumulation_steps=4, optim="paged_adamw_32bit", logging_steps=5,
                             learning_rate=2e-4, fp16=True, max_grad_norm=0.3, warmup_ratio=0.03,
                             lr_scheduler_type="constant", report_to="none")
    trainer = SFTTrainer(model=model, train_dataset=dataset, peft_config=lora,
                         formatting_func=format_example, args=args)
    trainer.train()
    trainer.model.save_pretrained(settings.adapters_path)
    print(f"Adapters saved to {settings.adapters_path}")


def check_dataset(path: str = "data/train.jsonl") -> dict:
    """Quick summary of the training file."""
    counts = {"extraction": 0, "classification": 0}
    with open(path) as f:
        for line in f:
            if line.strip():
                ex = json.loads(line)
                counts["extraction" if ex["response"].strip().startswith("{") else "classification"] += 1
    return counts
