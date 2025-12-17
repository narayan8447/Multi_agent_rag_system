import operator
from datetime import datetime
from typing import Optional, List, Literal
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate

# Internal Imports
from src.genai.mutlagentic.state import AgentState
from src.genai.mutlagentic.utils import get_llm
from src.genai.mutlagentic.tools import calculator_tool, websearch_tool, document_tool
from src.genai.mutlagentic.prompt_hub import DISPATCHER_PROMPT, CONTEXTUALIZE_PROMPT

# Init LLM
llm = get_llm()

# --- State Definition (Updated) ---
class HybridState(AgentState):
    loop_step: int # Safety counter

# --- Output Models ---
class RouterAnalysis(BaseModel):
    math_expression: Optional[str] = Field(None)
    web_query: Optional[str] = Field(None)
    pdf_query: Optional[str] = Field(None)
    pdf_org: Optional[str] = Field(None)

class ReviewerDecision(BaseModel):
    """Decide if we have the answer or need to loop."""
    next_action: Literal["finalize", "continue"] = Field(..., description="Finalize if answer is complete. Continue if missing info.")
    refined_query: Optional[str] = Field(None, description="If continuing, what is the new query to search for?")
    final_answer: Optional[str] = Field(None, description="If finalizing, the response to the user.")

# --- Nodes ---

def user_input_node(state: HybridState):
    """Entry: Initialize loop counter."""
    return {
        "timestamp": datetime.now().isoformat(),
        "tool_outputs": [],
        "loop_step": 0
    }

def contextualize_node(state: HybridState):
    """Memory Layer: Only runs on the FIRST pass."""
    if state["loop_step"] > 0:
        return {} # Skip contextualization on loops
        
    raw_query = state["query"]
    history = state["messages"][:-1]
    
    if len(history) > 0:
        print(f"--- NODE: MEMORY CONTEXTUALIZER ---")
        chain = CONTEXTUALIZE_PROMPT | llm
        new_query = chain.invoke({"messages": history, "query": raw_query}).content
        print(f"   Rewritten: {new_query}")
        return {"query": new_query}
    return {"query": raw_query}

def dispatcher_node(state: HybridState):
    print(f"--- NODE: DISPATCHER (Step {state['loop_step'] + 1}) ---")
    query = state["query"] 
    
    # If looping, we might want to clear previous tool outputs to avoid stale data context confusion
    # or keep them. Here we keep them but appending new ones is handled by operator.add
    
    try:
        chain = DISPATCHER_PROMPT | llm.with_structured_output(RouterAnalysis)
        result = chain.invoke({"query": query})
    except:
        result = RouterAnalysis()

    return {
        "math_input": result.math_expression,
        "web_input": result.web_query,
        "pdf_input": result.pdf_query,
        "pdf_org": result.pdf_org or "default",
        "loop_step": state["loop_step"] + 1
    }

# --- Tool Wrappers ---
def run_calculator(state: HybridState):
    return {"tool_outputs": [f"Calc: {calculator_tool(state['math_input'])}"]}

def run_web(state: HybridState):
    return {"tool_outputs": [f"Web: {websearch_tool(state['web_input'])}"]}

def run_pdf(state: HybridState):
    return {"tool_outputs": [f"PDF: {document_tool(state['pdf_input'], state['pdf_org'])}"]}

def reviewer_node(state: HybridState):
    """The Hybrid Magic: Decides to Loop or End."""
    print("--- NODE: REVIEWER ---")
    query = state["query"]
    tool_outputs = state.get("tool_outputs", [])
    context_str = "\n\n".join(tool_outputs)
    current_time = datetime.now().strftime("%A, %B %d, %Y")

    system = f"""Current Date: {current_time}.
    User Question: {query}
    gathered_information: {context_str}
    
    Analyze the gathered information.
    1. If it fully answers the User Question, choose 'finalize' and provide the answer.
    2. If information is missing (e.g. you found a company name but not the specific data asked), choose 'continue'.
    3. If 'continue', write a NEW refined query to find the missing piece.
    """
    
    # Force structured decision
    chain = ChatPromptTemplate.from_messages([("system", system)]) | llm.with_structured_output(ReviewerDecision)
    decision = chain.invoke({})
    
    if decision.next_action == "continue":
        print(f"   🔄 Looping with new query: {decision.refined_query}")
        return {"query": decision.refined_query} # Update query for next pass
    else:
        return {
            "final_answer": decision.final_answer,
            "messages": [AIMessage(content=decision.final_answer)]
        }

# --- Graph Build ---

graph = StateGraph(HybridState)

graph.add_node("user_input", user_input_node)
graph.add_node("contextualize", contextualize_node)
graph.add_node("dispatcher", dispatcher_node)
graph.add_node("calculator", run_calculator)
graph.add_node("websearch", run_web)
graph.add_node("document", run_pdf)
graph.add_node("reviewer", reviewer_node) # Replaces summarizer

# Flow
graph.set_entry_point("user_input")
graph.add_edge("user_input", "contextualize")
graph.add_edge("contextualize", "dispatcher")

# Conditional Logic (Fan-Out)
def dispatch_logic(state):
    routes = []
    if state.get("math_input"): routes.append("calculator")
    if state.get("web_input"): routes.append("websearch")
    if state.get("pdf_input"): routes.append("document")
    # If no tools needed, go straight to reviewer
    if not routes: return ["reviewer"]
    return routes

graph.add_conditional_edges(
    "dispatcher", 
    dispatch_logic, 
    {"calculator": "calculator", "websearch": "websearch", "document": "document", "reviewer": "reviewer"}
)

# Fan-In to Reviewer
graph.add_edge("calculator", "reviewer")
graph.add_edge("websearch", "reviewer")
graph.add_edge("document", "reviewer")

# Hybrid Loop Logic (Fan-Back or End)
def review_logic(state):
    # Safety break: Max 3 loops to prevent infinite costs
    if state["loop_step"] > 3:
        return END
        
    # If the reviewer wrote a final_answer, we are done
    if state.get("final_answer"):
        return END
    
    # Otherwise, loop back to dispatcher with the new query
    return "dispatcher"

graph.add_conditional_edges(
    "reviewer",
    review_logic,
    {END: END, "dispatcher": "dispatcher"}
)

# Compile
memory = MemorySaver()
app = graph.compile(checkpointer=memory)