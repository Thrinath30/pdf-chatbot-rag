import streamlit as st
from groq import Groq
import chromadb
import PyPDF2
from dotenv import load_dotenv
import os

load_dotenv()

# Setup
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

st.title("📄 PDF Chatbot")
st.write("Upload a PDF and ask anything!")

# Upload PDF
uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    # Extract text
    pdf_reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()

    # Store in vector DB
    chroma_client = chromadb.Client()
    collection = chroma_client.get_or_create_collection("pdf_chat")
    collection.add(documents=[text], ids=["doc1"])

    st.success("✅ PDF loaded! Ask me anything!")

    # Chat input
    question = st.text_input("Ask a question about your PDF:")

    if question:
        # Search
        results = collection.query(
            query_texts=[question],
            n_results=1
        )
        context = results['documents'][0][0]

        # Get answer
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": f"""Answer based on this context:
                {context}"""},
                {"role": "user", "content": question}
            ]
        )
        answer = response.choices[0].message.content

        st.write("### Answer:")
        st.write(answer)