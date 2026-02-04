import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain_pinecone import PineconeVectorStore
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

# 1. Professional UI Setup
st.set_page_config(page_title="Diligent AI Assistant", page_icon="⚖️")
st.title("Diligent Intelligence: Secure RAG Assistant")
st.markdown("---")

# 2. Initialize Fast Inference & Memory
@st.cache_resource
def init_rag():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = PineconeVectorStore(index_name=os.getenv("PINECONE_INDEX"), embedding=embeddings)
    llm = ChatGroq(temperature=0, model_name="llama3-8b-8192", groq_api_key=os.getenv("GROQ_API_KEY"))
    
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )

qa_chain = init_rag()

# 3. Conversational Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about Diligent's documentation..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # The key distinctive feature: Returning context sources
        response = qa_chain({"query": prompt})
        answer = response["result"]
        sources = [doc.metadata.get('source', 'Unknown') for doc in response["source_documents"]]
        
        full_response = f"{answer}\n\n**Sources utilized:** {', '.join(list(set(sources)))}"
        st.markdown(full_response)
        st.session_state.messages.append({"role": "assistant", "content": full_response})
