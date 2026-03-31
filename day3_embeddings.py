from sentence_transformers import SentenceTransformer
import chromadb

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Create vector database
client = chromadb.Client()
collection = client.create_collection("my_knowledge")

# Our documents (this is your knowledge base)
documents = [
    "RAG stands for Retrieval Augmented Generation",
    "Python is a popular programming language",
    "Machine learning is a subset of artificial intelligence",
    "Vector databases store embeddings for fast search",
    "LangChain is a framework for building AI applications"
]

# Store documents in vector DB
collection.add(
    documents=documents,
    ids=["doc1", "doc2", "doc3", "doc4", "doc5"]
)

# Search by meaning
query = "What is RAG?"
results = collection.query(
    query_texts=[query],
    n_results=2
)

print(f"Query: {query}")
print(f"Most relevant answers:")
for doc in results['documents'][0]:
    print(f"→ {doc}")