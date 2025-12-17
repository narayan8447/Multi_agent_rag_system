from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# 1. CONTEXTUALIZER
CONTEXTUALIZE_SYSTEM = """Given a chat history and the latest user question 
which might reference context in the chat history, formulate a standalone question 
which can be understood without the chat history. 
Do NOT answer the question, just rewrite it if needed and otherwise return it as is."""

CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", CONTEXTUALIZE_SYSTEM),
    MessagesPlaceholder(variable_name="messages"),
    ("human", "{query}"),
])

# 2. DISPATCHER (Updated for better detection)
DISPATCHER_SYSTEM = """You are a central dispatcher. Analyze the user's query and extract parameters for the correct tool.

RULES:
1. 'web_query': Use this for ANY question about:
   - Stock prices (e.g. "Amazon price", "MSFT stock")
   - Current events, news, weather, or sports.
   - Live data that changes daily.
2. 'math_expression': Use this for explicit calculations (e.g. "24 + 48", "50 * 10").
3. 'pdf_query': Use this for internal documents, risk factors, or 10-K reports.

Example: "Stock price of Amazon" -> web_query="current stock price Amazon"
Example: "50 plus 50" -> math_expression="50+50"
"""

DISPATCHER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", DISPATCHER_SYSTEM),
    ("human", "{query}")
])

# 3. SUMMARIZER (Updated to prevent hallucinations)
def get_summarizer_prompt(query, context):
    return f"""
    User Question: {query}
    
    Tool Results:
    {context}
    
    INSTRUCTIONS:
    1. Answer strictly based on the Tool Results above.
    2. If the Tool Results are empty or say "No results", reply: "I could not find current information for that."
    3. DO NOT hallucinate or use your internal training data for numbers/prices.
    """