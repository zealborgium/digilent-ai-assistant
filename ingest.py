import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

def run_ingestion():
    print("--- 📂 Loading Data ---")
    # Loads all .txt files from the /data folder
    loader = DirectoryLoader("./data", glob="./*.txt", loader_cls=TextLoader)
    docs = loader.load()

    print("--- ✂️ Chunking Content ---")
    # Split text into manageable pieces for the LLM
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    final_docs = splitter.split_documents(docs)

    print(f"--- 🧬 Generating Embeddings for {len(final_docs)} chunks ---")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    print("--- 🚀 Uploading to Pinecone ---")
    PineconeVectorStore.from_documents(
        final_docs, 
        embeddings, 
        index_name=os.getenv("PINECONE_INDEX")
    )
    print("--- ✅ Knowledge Base Ready! ---")

if __name__ == "__main__":
    run_ingestion()
