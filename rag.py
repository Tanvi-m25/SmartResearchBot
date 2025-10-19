from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# Example: initialize embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Load FAISS index from your local index folder
index = FAISS.load_local("indexes", embeddings)

def get_answer(query):
    # Simple similarity search + return top answer
    docs = index.similarity_search(query, k=3)
    answer = " ".join([doc.page_content for doc in docs])
    return answer
