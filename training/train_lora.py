import json
import os
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "dataset", "customer_support.jsonl")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "models", "qwen-customer-support-lora")
MAX_LENGTH = 256

class SupportDataset(Dataset):
    def __init__(self, path, tokenizer):
        self.rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                prompt = (
                    "<|im_start|>system\n"
                    "You are a polite, concise customer support assistant. "
                    "Do not invent order details or claim to perform account actions. "
                    "Ask the customer to contact a human agent for account-specific investigations."
                    "<|im_end|>\n"
                    f"<|im_start|>user\n{row['instruction']}<|im_end|>\n"
                    "<|im_start|>assistant\n"
                )
                answer = row["response"] + tokenizer.eos_token
                prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
                input_ids = (prompt_ids + answer_ids)[:MAX_LENGTH]
                labels = ([-100] * len(prompt_ids) + answer_ids)[:MAX_LENGTH]
                attention_mask = [1] * len(input_ids)
                self.rows.append({
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels
                })

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return {k: torch.tensor(v, dtype=torch.long) for k, v in self.rows[idx].items()}

def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    print("Loading tokenizer and base model. First run downloads the model.")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # CPU-only: float32 is the most compatible choice. This is not a 4-bit run.
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float32,
        low_cpu_mem_usage=True
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none"
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_dataset = SupportDataset(DATA_PATH, tokenizer)
    print(f"Training examples: {len(train_dataset)}")

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=1,
        save_strategy="epoch",
        report_to="none",
        fp16=False,
        bf16=False,
        dataloader_num_workers=0,
        gradient_checkpointing=True,
        optim="adamw_torch",
        remove_unused_columns=False
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer, padding=True, label_pad_token_id=-100
        )
    )
    trainer.train()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\nLoRA adapter saved to: {OUTPUT_DIR}")
    print("Training complete. Start the app with: streamlit run app.py")

if __name__ == "__main__":
    main()
