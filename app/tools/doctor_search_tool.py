"""
Tools allow AI agents to interact with external systems.

Here the agent will use this tool to search doctor information
from the vector database.
"""

from langchain.tools import tool
from rag.retriever import get_retriever

# Load retriever once when tool is created
retriever = get_retriever()


@tool
def search_doctor_information(query: str) -> str:
    """
    Search doctor information from the knowledge base.

    The agent calls this tool whenever the user asks
    something related to the doctor's profile or blogs.
    """

    # Retrieve relevant documents
    docs = retriever.invoke(query)

    # Combine document text into a single response
    results = []

    for doc in docs:
        results.append(doc.page_content)

    return "\n\n".join(results)