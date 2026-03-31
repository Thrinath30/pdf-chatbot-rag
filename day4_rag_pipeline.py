from groq import Groq
from sentence_transformers import SentenceTransformer
import chromadb
from dotenv import load_dotenv
import os

load_dotenv()

# Setup
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
chroma_client = chromadb.Client()
collection = chroma_client.create_collection("rag_knowledge")

# Knowledge Base (your documents)
documents = [
    "RAG stands for Retrieval Augmented Generation. It combines search and AI generation.",
    "LangChain is a framework that helps build AI powered applications easily.",
    "Vector databases store text as numbers called embeddings for fast search.",
    "Fine tuning means training an existing model on your own custom data.",
    "Prompt engineering is the skill of writing better prompts to get better AI outputs.",
    "ChromaDB is an open source vector database used to store embeddings locally."
]

# Store in Vector DB
collection.add(
    documents=documents,
    ids=[f"doc{i}" for i in range(len(documents))]
)

# RAG Function
def rag_answer(question):
    # Step 1 - Search relevant docs
    results = collection.query(
        query_texts=[question],
        n_results=2
    )
    context = "\n".join(results['documents'][0])

    # Step 2 - Send to LLM with context
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": f"""Answer the question using 
            only the context below:
            {context}"""},
            {"role": "user", "content": question}
        ]
    )
    return response.choices[0].message.content

# Test it!
questions = [
    "What is RAG?",
    "What is ChromaDB?",
    "How do I get better AI outputs?"
]

for q in questions:
    print(f"\nQ: {q}")
    print(f"A: {rag_answer(q)}")
    print("-" * 50)