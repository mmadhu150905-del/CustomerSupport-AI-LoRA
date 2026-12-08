# Customer Support Chatbot with LoRA

A CPU-oriented educational project using Qwen2.5-0.5B-Instruct, Hugging Face PEFT/LoRA, and Streamlit. Optional OpenAI API mode provides a hosted-model comparison; it does not fine-tune OpenAI's hosted model.

## Requirements
- Python 3.10 or 3.11 recommended
- 8 GB RAM minimum may be tight; 16 GB RAM recommended
- Internet for the first model download
- Several GB of free disk space
- CPU training can be very slow. LoRA reduces trainable parameters, not base-model memory requirements.

## Windows PowerShell setup
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Linux setup
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train the LoRA adapter
Run from the project root:
```bash
python training/train_lora.py
```
The script downloads Qwen2.5-0.5B-Instruct, applies LoRA, trains on `dataset/customer_support.jsonl`, and saves the adapter to `models/qwen-customer-support-lora`.

For a quick smoke test, change `num_train_epochs=2` to `1` in `training/train_lora.py`. Training speed depends heavily on CPU and RAM.

## Launch Streamlit
```bash
streamlit run app.py
```
Choose "LoRA fine-tuned Qwen" after training. Choose "Base Qwen" to compare the original model.

## Optional OpenAI comparison
1. Copy `.env.example` to `.env`.
2. Add your API key and model name.
3. In Streamlit choose "OpenAI API".

Never commit `.env` or share your API key. API usage may incur charges.

## Dataset format
Each JSONL row contains:
```json
{"instruction": "How can I return an item?", "response": "You can request a return..."}
```

## Notes
- This is a learning demo, not a production support system.
- The sample dataset contains generic policy examples. Replace them with your own approved, accurate company policies before deployment.
- Do not connect real order, payment, or customer systems without authentication, authorization, privacy controls, audit logs, and human escalation.
- Fine-tuning teaches response style and common patterns; it is not a reliable way to keep live order status or changing policies up to date. Use APIs or RAG for that information.
