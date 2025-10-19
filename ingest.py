import os
import torch
from sentence_transformers import SentenceTransformer

embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

DATA_PATH = "data"
INDEX_PATH = "indexes"

os.makedirs(INDEX_PATH, exist_ok=True)

for file in os.listdir(DATA_PATH):
    if file.endswith(".txt"):
        with open(os.path.join(DATA_PATH, file), "r", encoding="utf-8") as f:
            text = f.read()
        emb = embed_model.encode(text, convert_to_tensor=True)
        torch.save(emb, os.path.join(INDEX_PATH, file.replace(".txt", ".pt")))

print("All documents embedded successfully!")
