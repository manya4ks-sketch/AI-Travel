try:
    from langchain.chains import create_retrieval_chain
    print("langchain.chains import SUCCESS")
except ImportError as e:
    print(f"langchain.chains import FAILED: {e}")

try:
    from langchain_community.document_loaders import PyPDFLoader
    print("langchain_community import SUCCESS")
except ImportError as e:
    print(f"langchain_community import FAILED: {e}")
