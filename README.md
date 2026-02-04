# ⚖️ Diligent Intelligence: Governance-Aware RAG Assistant

A high-performance personal assistant built with **Llama 3**, **Pinecone**, and **Groq**. This project demonstrates a production-grade Retrieval-Augmented Generation (RAG) pipeline designed for secure, context-aware document querying.

## 🌟 Why This Project?

Built for the **Diligent** ecosystem, this assistant solves the problem of "LLM Hallucinations" by forcing the model to cite specific corporate data stored in a high-speed vector database.

## 🛠️ Technical Architecture

- **LLM:** Meta Llama 3 (8B) via **Groq** for sub-second inference latency.
- **Vector Database:** **Pinecone (Serverless)** for scalable semantic search.
- **Orchestration:** **LangChain** for RAG logic and source attribution.
- **Observability:** **LangSmith** integration for full-trace debugging and performance monitoring.
- **Embeddings:** Local `all-MiniLM-L6-v2` for privacy-first vectorization.

## 🚀 Quick Start

### 1. Environment Setup

Clone the repo and install dependencies:

```bash
pip install -r requirements.txt
```
