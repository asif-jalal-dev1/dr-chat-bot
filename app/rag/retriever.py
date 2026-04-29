"""
Retriever loads the vector database and searches for relevant content.

This is the core of the RAG system.
"""

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from config import VECTOR_DB_PATH


def get_retriever():

    # Create embedding model
    embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
    # Load existing vector database
    db = FAISS.load_local(
        VECTOR_DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    # Convert vector DB into retriever
    retriever = db.as_retriever(
        search_kwargs={"k": 3}  # return top 3 relevant chunks
    )

    return retriever