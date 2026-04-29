"""
LangGraph agent for the doctor chatbot.

LangGraph allows us to build structured AI workflows
instead of one single prompt.
"""

from typing import TypedDict

from langgraph.graph import StateGraph
from langchain_openai import ChatOpenAI

from tools.doctor_search_tool import search_doctor_information


# -------------------------------------------------------
# Define state structure
# -------------------------------------------------------

class AgentState(TypedDict):

    # User question
    question: str

    # Retrieved context from knowledge base
    context: str

    # Final answer
    answer: str


# -------------------------------------------------------
# Initialize language model
# -------------------------------------------------------

llm = ChatOpenAI(model="gpt-4o-mini")


# -------------------------------------------------------
# Retrieval Node
# -------------------------------------------------------

def retrieve_information(state: AgentState):
    """
    This node retrieves relevant information
    from the doctor knowledge base.
    """

    question = state["question"]

    # Call search tool
    context = search_doctor_information.invoke(question)

    return {"context": context}


# -------------------------------------------------------
# Answer Generation Node
# -------------------------------------------------------

def generate_answer(state: AgentState):
    """
    Generate final answer using retrieved context.
    """

    prompt = f"""
You are an AI assistant for a doctor's profile website.

Answer the user's question using the provided context.

Context:
{state['context']}

Question:
{state['question']}
"""

    response = llm.invoke(prompt)

    return {"answer": response.content}


# -------------------------------------------------------
# Build LangGraph
# -------------------------------------------------------

graph = StateGraph(AgentState)

# Add nodes
graph.add_node("retrieve", retrieve_information)
graph.add_node("generate", generate_answer)

# Define graph flow
graph.set_entry_point("retrieve")

graph.add_edge("retrieve", "generate")

# Compile graph
doctor_agent = graph.compile()