import os
import streamlit as st
from dotenv import load_dotenv
from model_loader import LocalSupportModel

load_dotenv()
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
ADAPTER_DIR = os.path.join(PROJECT_ROOT, "models", "qwen-customer-support-lora")
st.set_page_config(page_title="Customer Support AI", page_icon="💬", layout="wide")
st.title("💬 Customer Support AI")
st.caption("Qwen 2.5 0.5B · LoRA fine-tuning · Optional OpenAI comparison")

@st.cache_resource
def load_local(use_lora):
    return LocalSupportModel(use_lora=use_lora)

def openai_answer(question, history):
    from openai import OpenAI
    key = os.getenv("OPENAI_API_KEY")
    if not key or key == "your_openai_api_key_here":
        raise ValueError("Add your OpenAI API key to the .env file first.")
    client = OpenAI(api_key=key)
    messages = [{
        "role": "system",
        "content": (
            "You are a polite customer support assistant. Do not invent order details "
            "or claim to perform account actions. Never request passwords, OTPs, CVV, "
            "or full card numbers. Direct account-specific cases to human support."
        )
    }]
    messages.extend([{"role": m["role"], "content": m["content"]} for m in history[-6:]])
    messages.append({"role": "user", "content": question})
    result = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=messages,
        temperature=0.3
    )
    return result.choices[0].message.content

with st.sidebar:
    st.header("Settings")
    mode = st.selectbox(
        "Choose response model",
        ["LoRA fine-tuned Qwen", "Base Qwen", "OpenAI API"]
    )
    st.info("The OpenAI option is an API comparison. OpenAI's hosted model is not being LoRA-trained here.")
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input(
    "Ask a customer support question",
    submit_mode="disable",
)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Generating response..."):
            try:
                history = st.session_state.messages[:-1]
                if mode == "OpenAI API":
                    answer = openai_answer(question, history)
                else:
                    use_lora = mode == "LoRA fine-tuned Qwen"
                    if use_lora and not os.path.isdir(ADAPTER_DIR):
                        st.warning("LoRA adapter not found. Run the training script first.")
                        local = load_local(False)
                    else:
                        local = load_local(use_lora)
                    answer = local.answer(question, history)
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as exc:
                st.error(f"Error: {exc}")
