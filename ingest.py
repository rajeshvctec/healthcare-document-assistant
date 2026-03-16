import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

def ingest_documents(uploaded_files, session_id: str):
    """
    Takes a list of uploaded PDF file paths and ingests them
    into a session-specific ChromaDB collection.
    Each user session gets its own isolated vector store.
    """
    documents = []

    for file_path in uploaded_files:
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        documents.extend(docs)

    print(f"Loaded {len(documents)} pages from {len(uploaded_files)} files")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")

    embeddings = OpenAIEmbeddings()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=f"./chroma_db/{session_id}"
    )

    print(f"Ingestion complete for session {session_id}")
    return vectorstore
