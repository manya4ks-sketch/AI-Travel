import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage
import operator
from logger_config import logger

# Define state
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]

# Define tool
def search_flights(destination: str) -> str:
    """Useful to mock search for flights to a specific destination."""
    logger.info(f"Tool 'search_flights' called with destination: {destination}")
    return f"Flight to {destination} is available for $500, departing next Monday."

def get_weather(location: str) -> str:
    """Useful to mock weather lookup for a destination."""
    logger.info(f"Tool 'get_weather' called with location: {location}")
    return f"The weather in {location} is currently 75F and sunny."

def create_agent():
    # Setup LLM with tools
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    tools = [search_flights, get_weather]
    llm_with_tools = llm.bind_tools(tools)
    
    # Define agent node
    def agent(state: AgentState):
        messages = state["messages"]
        if not any(isinstance(m, SystemMessage) for m in messages):
            # Inject system message if not present
            sys_msg = SystemMessage(content="You are an advanced AI Travel Agent. You can help user plan trips and look up mocked flights and weather using tools.")
            messages = [sys_msg] + messages
            
        logger.info("Agent node calling LLM")
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}
        
    # Define tool node
    def tool_executor(state: AgentState):
        messages = state["messages"]
        last_message = messages[-1]
        
        tool_outputs = []
        for tool_call in last_message.tool_calls:
            try:
                # Mock tool routing
                if tool_call["name"] == "search_flights":
                    result = search_flights(**tool_call["args"])
                elif tool_call["name"] == "get_weather":
                    result = get_weather(**tool_call["args"])
                else:
                    result = f"Error: Tool {tool_call['name']} not found."
                    
                tool_outputs.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
            except Exception as e:
                logger.error(f"Error executing tool {tool_call['name']}: {e}", exc_info=True)
                tool_outputs.append(ToolMessage(content=f"Error executing tool: {e}", tool_call_id=tool_call["id"]))
                
        return {"messages": tool_outputs}
        
    # Define routing logic
    def should_continue(state: AgentState) -> str:
        messages = state["messages"]
        last_message = messages[-1]
        if last_message.tool_calls:
            return "tools"
        return END

    # Build Graph
    workflow = StateGraph(AgentState)
    
    workflow.add_node("agent", agent)
    workflow.add_node("tools", tool_executor)
    
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", should_continue, ["tools", END])
    workflow.add_edge("tools", "agent")
    
    app_graph = workflow.compile()
    logger.info("LangGraph agent created and compiled.")
    return app_graph
