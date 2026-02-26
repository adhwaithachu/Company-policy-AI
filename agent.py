import torch
import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer

# =============================
# 1️⃣ Load LLM
# =============================

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("Loading LLM...")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32
)

model.eval()

# =============================
# 2️⃣ Load & Split Document
# =============================

print("Loading company policy...")

with open("documents/company_policy.txt", "r", encoding="utf-8") as f:
    document_text = f.read()

# Split by lines (each policy rule separate)
chunks = [line.strip() for line in document_text.split("\n") if line.strip()]

# =============================
# 3️⃣ Create Embeddings
# =============================

print("Creating embeddings...")

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

chunk_embeddings = embedding_model.encode(chunks)
chunk_embeddings = np.array(chunk_embeddings).astype("float32")

dimension = chunk_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(chunk_embeddings)

# =============================
# 4️⃣ Retrieval Function
# =============================

def retrieve_context(query):
    query_embedding = embedding_model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    distances, indices = index.search(query_embedding, 1)

    return chunks[indices[0][0]]

# =============================
# 5️⃣ Chat Loop
# =============================

print("🤖 Local Policy AI Agent")
print("Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    context = retrieve_context(user_input)

    prompt = f"""
Answer the question using ONLY the policy below.
Give only one short sentence.

Policy:
{context}

Question: {user_input}

Answer:
"""

    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=40,
            temperature=0.1,
            do_sample=False
        )

    response = tokenizer.decode(output[0], skip_special_tokens=True)

    answer = response.replace(prompt, "").strip()
    answer = answer.split("\n")[0]

    print("\nAgent:", answer, "\n")