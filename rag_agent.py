import tempfile
import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from logger_config import logger

def process_document(uploaded_file):
    """Processes uploaded document and returns a retriever."""
    if not uploaded_file:
        return None
    
    logger.info(f"Processing uploaded file: {uploaded_file.name}")
    try:
        suffix = os.path.splitext(uploaded_file.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_filepath = tmp_file.name

        if uploaded_file.name.lower().endswith('.pdf'):
            loader = PyPDFLoader(tmp_filepath)
        elif uploaded_file.name.lower().endswith('.txt'):
            loader = TextLoader(tmp_filepath)
        else:
            logger.error("Unsupported file type")
            return None
        
        docs = loader.load()
        logger.info(f"Loaded {len(docs)} pages/documents.")

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(docs)

        embeddings = OpenAIEmbeddings()
        vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
        
        os.unlink(tmp_filepath)
        return vectorstore.as_retriever()
        
    except Exception as e:
        logger.error(f"Error processing document: {e}", exc_info=True)
        return None

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def get_rag_chain(retriever):
    """Creates a RAG chain with the given retriever."""
    if not retriever:
        return None
    
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    
    prompt = ChatPromptTemplate.from_template(
        """You are an AI Travel Agent assistant. Use the retrieved context to help answer the traveler's question.
If you don't know the answer from the context, say so honestly. Keep your answer concise and helpful.

Context:
{context}

Question: {question}

Answer:"""
    )
    
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain
