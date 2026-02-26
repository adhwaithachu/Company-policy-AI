import streamlit as st
import torch
import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer

# =============================
# Page Config
# =============================

st.set_page_config(
    page_title="Policy AI Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Company Policy AI Assistant")
st.caption("Ask anything about internal company policies")

# =============================
# Load Model (Only Once)
# =============================

@st.cache_resource
def load_models():
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32
    )

    embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    return tokenizer, model, embedding_model

tokenizer, model, embedding_model = load_models()

# =============================
# Load & Index Document
# =============================

@st.cache_resource
def load_index():
    with open("documents/company_policy.txt", "r", encoding="utf-8") as f:
        text = f.read()

    chunks = [line.strip() for line in text.split("\n") if line.strip()]

    embeddings = embedding_model.encode(chunks)
    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return chunks, index

chunks, index = load_index()

# =============================
# Retrieval Function
# =============================

def retrieve_context(query):
    query_embedding = embedding_model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    distances, indices = index.search(query_embedding, 1)

    return chunks[indices[0][0]]

# =============================
# Chat Memory
# =============================

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# =============================
# User Input
# =============================

if prompt := st.chat_input("Ask about company policies..."):

    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    context = retrieve_context(prompt)

    final_prompt = f"""
Answer using ONLY this policy:
{context}

Question: {prompt}

Give one short sentence:
"""

    inputs = tokenizer(final_prompt, return_tensors="pt")

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=40,
            temperature=0.1,
            do_sample=False
        )

    response = tokenizer.decode(output[0], skip_special_tokens=True)
    answer = response.replace(final_prompt, "").strip().split("\n")[0]

    st.session_state.messages.append({"role": "assistant", "content": answer})

    with st.chat_message("assistant"):
        st.markdown(answer)