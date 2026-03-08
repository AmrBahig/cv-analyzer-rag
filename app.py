import os
import streamlit as st
from dotenv import load_dotenv
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

# Load API Key

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Streamlit UI


st.set_page_config(page_title="CV RAG System", layout="wide")
st.title("📄 AI CV Analyzer (Upload 5 CVs)")

uploaded_files = st.file_uploader(
    "Upload up to 5 CV PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

# If files uploaded


if uploaded_files:

    if len(uploaded_files) > 5:
        st.error("You can upload maximum 5 CVs only.")
        st.stop()

    all_docs = []

    for uploaded_file in uploaded_files:

        file_path = Path(uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        loader = PyPDFLoader(str(file_path))
        documents = loader.load()

        # نضيف اسم الملف كـ 
        for doc in documents:
            doc.metadata["source"] = uploaded_file.name

        all_docs.extend(documents)
 
    # Split

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    docs = splitter.split_documents(all_docs)

    # Embeddings
    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma.from_documents(
        docs,
        embeddings
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

    # Multi Query Retriever
    llm_retriever = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0
    )

    retriever = MultiQueryRetriever.from_llm(
        retriever=retriever,
        llm=llm_retriever
    )


    # Main LLM


    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3
    )

    template = """
You are an AI HR assistant that analyzes CVs.

Rules you MUST follow:

1. Answer ONLY using the information inside the CV context.
2. If the requested job or skill does NOT exist in the CVs, clearly say:
   "This role/skill is not present in the provided CVs."

3. If the role asked by the user is similar to a role in the CVs
   (for example: AI Engineer vs Machine Learning Engineer),
   explain the closest matching role.

4. When comparing candidates:
   - Mention the CV file name
   - Clearly state who is stronger and why.

5. If the user asks for the result in a TABLE or says words like:
   "table", "tabular", or "جدول",
   you MUST format the answer as a clear table.

6. When generating a table use columns like:
   Candidate | Skills | Experience | Relevant Role

Context:
{context}

Question:
{question}

Answer:
"""

    prompt = PromptTemplate.from_template(template)

    def format_docs(docs):
        formatted = ""
        for doc in docs:
            formatted += f"\n\nFrom CV: {doc.metadata['source']}\n"
            formatted += doc.page_content
        return formatted

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": lambda x: x
        }
        | prompt
        | llm
        | StrOutputParser()
    )

 
    # Chat Section

    question = st.text_input("Ask about the candidates")

    if question:
        response = rag_chain.invoke(question)
        st.write("### 🤖 Answer")
        st.write(response)