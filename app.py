import streamlit as st
import os
from rag_agent import process_document, get_rag_chain
from graph_agent import create_agent
from logger_config import logger
from langchain_core.messages import HumanMessage, AIMessage

from dotenv import load_dotenv

# App Config
st.set_page_config(page_title="AI Travel Agent App", layout="wide")

# Load environment variables
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

# Sidebar for Setup
with st.sidebar:
    st.title("⚙️ System Status")
    
    if api_key:
        st.success("API Key loaded securely from environment.")
        logger.info("OpenAI API Key loaded from .env")
    else:
        st.error("No API Key detected! Please configure your .env file.")

st.title("AI Travel Agent Assistant ✈️🌍")

# Tabs for Track A and Track B
tab1, tab2 = st.tabs(["RAG Document Chatbot (Track A)", "LangGraph Advanced Agent (Track B)"])

# ====== TAB 1: RAG CHATBOT ======
with tab1:
    st.header("Chat with Travel Guides (PDF/TXT)")
    
    uploaded_file = st.file_uploader("Upload a travel document", type=["pdf", "txt"])
    
    if "rag_chat_history" not in st.session_state:
        st.session_state.rag_chat_history = []
        
    if "retriever" not in st.session_state and uploaded_file is not None and api_key:
        with st.spinner("Processing document..."):
            st.session_state.retriever = process_document(uploaded_file)
            if st.session_state.retriever:
                st.success("Document processed and ready for questions!")
            else:
                st.error("Error processing document. Check logs.")
                
    for msg in st.session_state.rag_chat_history:
        st.chat_message(msg["role"]).write(msg["content"])

    if prompt := st.chat_input("Ask a question about the uploaded document:", key="rag_input"):
        st.session_state.rag_chat_history.append({"role": "user", "content": prompt})
        st.chat_message("user").write(prompt)
        
        if not api_key:
            st.error("Please enter your OpenAI API key.")
        elif "retriever" not in st.session_state or st.session_state.retriever is None:
            st.error("Please upload and process a document first.")
        else:
            rag_chain = get_rag_chain(st.session_state.retriever)
            with st.spinner("Thinking..."):
                try:
                    answer = rag_chain.invoke(prompt)
                    st.chat_message("assistant").write(answer)
                    st.session_state.rag_chat_history.append({"role": "assistant", "content": answer})
                    logger.info("Generated RAG response successfully.")
                except Exception as e:
                    st.error(f"Error details: {str(e)}")
                    logger.error(f"Error during RAG invocation: {e}", exc_info=True)


# ====== TAB 2: LANGGRAPH AGENT ======
with tab2:
    st.header("Advanced Travel Agent")
    st.caption("This agent can use tools to search mocked flights and weather.")
    
    if "graph_chat_history" not in st.session_state:
        st.session_state.graph_chat_history = []
        
    for msg in st.session_state.graph_chat_history:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        st.chat_message(role).write(msg.content)
        
    if prompt := st.chat_input("Ask the travel agent (e.g., 'What is the weather in Hawaii?'):", key="graph_input"):
        st.chat_message("user").write(prompt)
        h_msg = HumanMessage(content=prompt)
        st.session_state.graph_chat_history.append(h_msg)
        
        if not api_key:
            st.error("Please enter your OpenAI API key.")
        else:
            try:
                with st.spinner("Agent is reasoning..."):
                    agent = create_agent()
                    
                    config = {"configurable": {"thread_id": "1"}}
                    
                    # Call agent
                    inputs = {"messages": [h_msg]}
                    response = agent.invoke(inputs)
                    
                    # The response messages contains all new messages. We want the last one.
                    final_msg = response["messages"][-1]
                    st.chat_message("assistant").write(final_msg.content)
                    st.session_state.graph_chat_history.append(final_msg)
                    logger.info("LangGraph agent responded successfully.")
            except Exception as e:
                st.error(f"Failed to run agent. Check API Key and limits. Error: {e}")
                logger.error(f"Error during LangGraph invocation: {e}", exc_info=True)
