import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
ADAPTER_DIR = os.path.join(PROJECT_ROOT, "models", "qwen-customer-support-lora")

class LocalSupportModel:
    def __init__(self, use_lora=True):
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        self.base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, dtype=torch.float32, low_cpu_mem_usage=True
        )
        if use_lora and os.path.isdir(ADAPTER_DIR):
            self.model = PeftModel.from_pretrained(self.base, ADAPTER_DIR)
            self.model_name = "Qwen + LoRA"
        else:
            self.model = self.base
            self.model_name = "Base Qwen (no LoRA)"
        self.model.eval()

    def answer(self, question, history=None):
        messages = [
            {"role": "system", "content": (
                "You are a polite customer support assistant. Give concise, helpful answers. "
                "Never invent order status, issue refunds, or claim to access customer accounts. "
                "For account-specific issues, direct the customer to human support. "
                "Never ask for passwords, OTPs, CVV, or full card numbers."
            )}
        ]
        for item in (history or [])[-6:]:
            if item["role"] in ("user", "assistant"):
                messages.append({"role": item["role"], "content": item["content"]})
        messages.append({"role": "user", "content": question})

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=180,
                do_sample=True,
                temperature=0.3,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id
            )
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
