from flask import Flask, request, jsonify
from rag import get_answer  # assuming your rag.py has this function

app = Flask(__name__)

@app.route("/")
def home():
    return "SmartResearchBot is running! Use /ask endpoint to query."

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    question = data.get("question", "")
    if not question:
        return jsonify({"error": "No question provided"}), 400

    # Call your RAG + HuggingFace pipeline
    answer = get_answer(question)  # implement this in rag.py
    return jsonify({"question": question, "answer": answer})

if __name__ == "__main__":
    app.run(debug=True)
