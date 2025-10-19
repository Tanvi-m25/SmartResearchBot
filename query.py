# query.py - FREE version using HuggingFace
import os
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

# Load documents
print("Loading documents...")
with open("documents.txt", "r", encoding="utf-8") as f:
    documents = f.read()

# Split into chunks
print("Splitting text into chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = text_splitter.split_text(documents)
print(f"Created {len(chunks)} chunks")

# Create FREE embeddings using HuggingFace
print("Creating embeddings (using FREE HuggingFace model)...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_texts(chunks, embeddings)
print("Vector store created!")

# Use FREE HuggingFace model for generation
from transformers import pipeline
generator = pipeline("text2text-generation", model="google/flan-t5-base")

# Interactive loop
print("\n" + "="*50)
print("SmartResearchBot is ready! (FREE HuggingFace version)")
print("Type your questions (or 'exit' to quit)")
print("="*50 + "\n")

while True:
    user_query = input("You: ").strip()
    
    if user_query.lower() in ['exit', 'quit', 'q']:
        print("Goodbye!")
        break
    
    if not user_query:
        continue
    
    try:
        # Retrieve relevant documents
        docs = vectorstore.similarity_search(user_query, k=3)
        context = "\n\n".join([doc.page_content for doc in docs])
        
        # Create prompt
        prompt = f"Context: {context}\n\nQuestion: {user_query}\n\nAnswer:"
        
        # Get response using FREE model
        response = generator(prompt, max_length=200, do_sample=True)
        print(f"\nBot: {response[0]['generated_text']}\n")
        
    except Exception as e:
        print(f"Error: {e}\n")