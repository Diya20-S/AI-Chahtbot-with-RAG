import streamlit as st
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain


st.title("RAG Chatbot")

if 'messages' not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    st.chat_message(message['role']).markdown(message['content'])


@st.cache_resource
@st.cache_resource
def get_vectorstore():
    pdf_path = os.path.join(os.getcwd(), "reflexion.pdf")

    if not os.path.exists(pdf_path):
        st.error(f"File not found at {pdf_path}")
        return None

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    st.write("Loaded documents:", len(documents))  # DEBUG

    if len(documents) == 0:
        st.error("PDF loaded but no content found.")
        return None

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    docs = text_splitter.split_documents(documents)

    st.write("Chunks created:", len(docs))  # DEBUG

    if len(docs) == 0:
        st.error("Text splitting failed.")
        return None

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L12-v2"
    )

    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore

    if vectorstore is None:
        st.stop()

prompt = st.chat_input("Pass your prompt here!")

if prompt:
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append(
        {'role': 'user', 'content': prompt}
    )

    load_dotenv()

    groq_chat = ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.1-8b-instant"
    )

    try:
        vectorstore = get_vectorstore()

        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        prompt_template = ChatPromptTemplate.from_template(
            """Answer the question based only on the context below:
            {context}
            Question: {input}
            """
        )

        document_chain = create_stuff_documents_chain(
            groq_chat, prompt_template
        )

        retrieval_chain = create_retrieval_chain(
            retriever, document_chain
        )

        result = retrieval_chain.invoke({"input": prompt})

        response = result["answer"]

        st.chat_message("assistant").markdown(response)
        st.session_state.messages.append(
            {'role': 'assistant', 'content': response}
        )

    except Exception as e:
        st.error(f"Error: {str(e)}")