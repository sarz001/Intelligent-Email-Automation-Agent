"""The local model: Phi-3-mini, 4-bit, with the fine-tuned LoRA adapters.

Everything runs on your machine, so email content never goes to an external API.
"""
import json

from . import prompts


class Phi3Local:
    def __init__(self, settings):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16)
        base = AutoModelForCausalLM.from_pretrained(settings.base_model, quantization_config=quant,
                                                    device_map="auto", trust_remote_code=True)
        self.model = PeftModel.from_pretrained(base, settings.adapters_path)
        self.tokenizer = AutoTokenizer.from_pretrained(settings.base_model, trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate(self, system: str, user: str, max_new_tokens: int) -> str:
        prompt = f"<|system|>\n{system}<|end|>\n<|user|>\n{user}<|end|>\n<|assistant|>\n"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      eos_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# ---- helpers shared by the agent and the evaluation ----

def normalise_label(raw: str) -> str:
    raw = (raw or "").lower()
    for label in ("deadline", "question"):
        if label in raw:
            return label
    return "other"


def classify(llm, email_text: str) -> str:
    return normalise_label(llm.generate(prompts.CLASSIFICATION_SYSTEM, email_text, 10))


def extract(llm, email_text: str, received: str) -> dict | None:
    raw = llm.generate(prompts.EXTRACTION_SYSTEM, prompts.extraction_user(email_text, received), 100)
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        data = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not data.get("task") or not data.get("deadline"):
        return None
    return data


def draft_reply(llm, email_text: str, history: list[str]) -> str:
    return llm.generate(prompts.REPLY_SYSTEM, prompts.reply_user(email_text, history), 200)
