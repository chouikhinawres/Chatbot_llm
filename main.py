import os
import shutil
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM, OllamaEmbeddings

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

# -----------------------------
# CONFIG
# -----------------------------
VECTOR_DIR = "vectorstore"
os.makedirs(VECTOR_DIR, exist_ok=True)

st.set_page_config(page_title="PDF RAG Chatbot", layout="centered")
st.title("📄🤖 PDF Chatbot with RAG (Ollama)")

# -----------------------------
# MODELS
# -----------------------------
llm = OllamaLLM(model="mistral")
embeddings = OllamaEmbeddings(model="mistral")

# -----------------------------
# UPLOAD PDF
# -----------------------------
uploaded_pdf = st.file_uploader("📤 Upload a PDF", type=["pdf"])

if uploaded_pdf:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_pdf.read())

    st.info("📄 PDF loaded. Processing...")

    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(documents)

    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(VECTOR_DIR)

    st.success("✅ PDF vectorized and stored")

# -----------------------------
# LOAD VECTORSTORE
# -----------------------------
index_path = os.path.join(VECTOR_DIR, "index.faiss")

if os.path.exists(index_path):
    vectorstore = FAISS.load_local(
        VECTOR_DIR,
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # -----------------------------
    # PROMPT (STRICT RAG)
    # -----------------------------
    prompt = PromptTemplate.from_template("""
You are a PDF assistant.
Answer ONLY using the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}
""")

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )

    # -----------------------------
    # CHAT
    # -----------------------------
    st.divider()
    question = st.text_input("❓ Ask a question about the PDF")

    if question:
        with st.spinner("🤔 Thinking..."):
            answer = rag_chain.invoke(question)

        st.markdown("### ✅ Answer")
        st.write(answer)

else:
    st.warning("⬆️ Upload a PDF to start")

# -----------------------------
# RESET
# -----------------------------
if st.button("🗑 Reset vector database"):
    if os.path.exists(VECTOR_DIR):
        shutil.rmtree(VECTOR_DIR)
    st.success("Vectorstore deleted. Upload a new PDF.")
