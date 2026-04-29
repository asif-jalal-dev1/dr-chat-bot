"""
This script converts CSV website content into a vector database.

Why we need this:

LLMs cannot search large documents efficiently.
Instead we convert text into embeddings and store them in a vector database.

Later we will retrieve relevant chunks using semantic search.
"""

import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from config import VECTOR_DB_PATH


def build_vector_database():

    # ---------------------------------------------------
    # STEP 1: Load CSV file containing website content
    # ---------------------------------------------------
    df = pd.read_csv("D:\Learning\dr-chat-bot\data\doctor_profile.csv")

    documents = []

    # ---------------------------------------------------
    # STEP 2: Convert CSV rows into LangChain Documents
    # ---------------------------------------------------

    for _, row in df.iterrows():

        # Combine title + content to improve retrieval quality
        text = f"{row['title']}\n{row['content']}"

        # Metadata helps the chatbot explain sources later
        metadata = {
            "url": row.get("url", ""),
            "page_type": row.get("page_type", ""),
            "source": row.get("source", "")
        }

        # Create document object
        doc = Document(page_content=text, metadata=metadata)

        documents.append(doc)

    # ---------------------------------------------------
    # STEP 3: Split large documents into smaller chunks
    # ---------------------------------------------------

    splitter = RecursiveCharacterTextSplitter(

        # Maximum characters per chunk
        chunk_size=500,

        # Overlap preserves context between chunks
        chunk_overlap=50
    )

    split_docs = splitter.split_documents(documents)

    # ---------------------------------------------------
    # STEP 4: Create embeddings
    # ---------------------------------------------------

    # embeddings = OpenAIEmbeddings(model='text-embedding-ada-002')
    embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
    # ---------------------------------------------------
    # STEP 5: Store embeddings in FAISS vector database
    # ---------------------------------------------------

    vector_db = FAISS.from_documents(split_docs, embeddings)

    # Save database locally
    vector_db.save_local(VECTOR_DB_PATH)

    print("✅ Vector database created successfully!")


if __name__ == "__main__":
    build_vector_database()