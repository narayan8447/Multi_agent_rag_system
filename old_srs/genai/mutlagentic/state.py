import operator
from typing import Annotated, List, TypedDict, Optional
from langchain_core.messages import BaseMessage

class AgentState(TypedDict):
    # standard LangGraph memory (appends new messages to history)
    messages: Annotated[List[BaseMessage], operator.add]
    
    # The active query (rewritten if history exists)
    query: str
    
    # Dispatcher slots (Parallel execution slots)
    math_input: Optional[str]
    web_input: Optional[str]
    pdf_input: Optional[str]
    pdf_org: Optional[str]
    
    # Accumulate results from tools
    tool_outputs: Annotated[List[str], operator.add] 
    
    final_answer: str
    timestamp: str