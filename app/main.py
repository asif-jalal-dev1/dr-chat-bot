"""
Simple CLI chatbot for testing the LangGraph agent.
"""

from agents.doctor_agent import doctor_agent


def chat():

    print("Doctor AI Chatbot")
    print("Type 'exit' to stop\n")

    while True:

        question = input("You: ")

        if question.lower() == "exit":
            break

        result = doctor_agent.invoke({
            "question": question
        })

        print("\nBot:", result["answer"])
        print()


if __name__ == "__main__":
    chat()