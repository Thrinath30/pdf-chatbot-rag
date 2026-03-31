from groq import Groq
import chromadb
import PyPDF2
from dotenv import load_dotenv
import os

load_dotenv()

# Setup
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
chroma_client = chromadb.Client()
collection = chroma_client.create_collection("pdf_knowledge")

# Step 1 - Extract text from PDF
def extract_pdf_text(pdf_path):
    text_chunks = []
    with open(pdf_path, 'rb') as file:
        pdf_reader = PyPDF2.PdfReader(file)
        for page_num, page in enumerate(pdf_reader.pages):
            text = page.extract_text()
            if text.strip():
                text_chunks.append({
                    "text": text,
                    "page": page_num + 1
                })
    return text_chunks

# Step 2 - Store in Vector DB
def store_in_vectordb(chunks):
    documents = [chunk["text"] for chunk in chunks]
    ids = [f"page_{chunk['page']}" for chunk in chunks]
    collection.add(documents=documents, ids=ids)
    print(f"✅ Stored {len(chunks)} pages in Vector DB!")

# Step 3 - Ask questions
def ask_pdf(question):
    results = collection.query(
        query_texts=[question],
        n_results=2
    )
    context = "\n".join(results['documents'][0])
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": f"""You are a helpful assistant. 
            Answer based only on this context:
            {context}"""},
            {"role": "user", "content": question}
        ]
    )
    return response.choices[0].message.content

# Run it!
print("📄 Loading PDF...")
chunks = extract_pdf_text("Thrinath-Resume.pdf")
store_in_vectordb(chunks)

print("\n🤖 PDF Chatbot Ready! Ask me anything!\n")

# Test questions
questions = [
    "What are the skills mentioned?",
    "What is the education background?",
    "What projects are mentioned?"
]

for q in questions:
    print(f"Q: {q}")
    print(f"A: {ask_pdf(q)}")
    print("-" * 50)