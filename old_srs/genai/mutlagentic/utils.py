from langchain_ollama import ChatOllama

def get_llm(model_name="granite4:3b", temperature=0):
    """Factory to get the LLM instance."""
    return ChatOllama(model=model_name, temperature=temperature)