# run_cli.py

"""
Command-Line Interface (CLI) for the Multi-Agent RAG System.
"""

import sys
import os
import argparse
from dotenv import load_dotenv
import datetime

# Suppress TensorFlow Warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Ensure 'src' directory is in the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

try:
    from src.genai.mutlagentic.graph import app
    from langchain_core.messages import HumanMessage, AIMessage
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Please ensure you are in the correct environment and all requirements are installed.")
    sys.exit(1)


def main_chat_loop(verbose: bool = False):
    print("Type 'exit' or 'quit' to end the chat.\n")

    chat_history = []

    # Current date for context
    current_date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    print(f"(Context: Today's date is {current_date_str})")

    print("--- Waking up the Agent Brain... ---")
    try:
        # Send a tiny "warm-up" ping
        app.invoke({"messages": [HumanMessage(content="hi")], "current_date": current_date_str})
        print("--- Brain is ready! ---\n")
    except:
        pass

    while True:
        query = input("\nQuery: ").strip()
        if query.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        try:
            print("\n--- Agent Running ---")

            messages_to_send = chat_history + [HumanMessage(content=query)]

            graph_input = {
                "messages": messages_to_send,
                "current_date": current_date_str
            }

            if verbose:
                print("--- (Verbose Stream) ---")
                final_answer = ""
                for chunk in app.stream(graph_input):
                    print(chunk)
                    print("----------------------------------------")
                    if "__end__" in chunk:
                        final_answer = chunk["__end__"]["messages"][-1].content
            else:
                response = app.invoke(graph_input)
                final_answer = response["messages"][-1].content

            print("\n--- Response ---")
            print(final_answer)
            print("-" * 80)

            chat_history.append(HumanMessage(content=query))
            chat_history.append(AIMessage(content=final_answer))

        except Exception as e:
            print(f"Agent error: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the LangGraph agent in your terminal.")
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Run in verbose (streaming) mode to see all graph steps."
    )
    args = parser.parse_args()

    load_dotenv()

    main_chat_loop(verbose=args.verbose)
