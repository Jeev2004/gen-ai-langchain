import os
from dotenv import load_dotenv
import streamlit as st

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ==========================================================
# Load Environment Variables
# ==========================================================

load_dotenv()

os.environ["USER_AGENT"] = "NewsResearchBot/1.0"

groq_api_key = os.getenv("GROQ_API_KEY")

# ==========================================================
# Initialize LLM
# ==========================================================

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=groq_api_key
)

# ==========================================================
# Embeddings
# ==========================================================

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

# ==========================================================
# MAP Prompt
# ==========================================================

map_prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant.

Answer ONLY using the information provided in the context.

If the answer is not present, reply:

"I don't have enough information from this chunk."

Question:
{question}

Context:
{context}
""")

map_chain = map_prompt | llm | StrOutputParser()

# ==========================================================
# REDUCE Prompt
# ==========================================================

reduce_prompt = ChatPromptTemplate.from_template("""
You are given answers produced from multiple document chunks.

Combine them into one complete answer.

Instructions:

- Remove duplicate information.
- Merge complementary information.
- Ignore answers that say they don't have enough information.
- Do not hallucinate.
- Use only the supplied answers.

Question:
{question}

Chunk Answers:

{answers}
""")

reduce_chain = reduce_prompt | llm | StrOutputParser()

# ==========================================================
# Streamlit UI
# ==========================================================

st.set_page_config(page_title="News Research Tool")

st.title("News Research Tool")

st.sidebar.title("News Article URLs")

url1 = st.sidebar.text_input("URL 1")
url2 = st.sidebar.text_input("URL 2")
url3 = st.sidebar.text_input("URL 3")

process_button = st.sidebar.button("Process URLs")

# ==========================================================
# Build Vector Store
# ==========================================================

if process_button:

    urls = [u for u in [url1, url2, url3] if u.strip()]

    if len(urls) == 0:
        st.sidebar.error("Please enter at least one URL.")
    else:

        with st.spinner("Loading articles..."):

            loader = WebBaseLoader(urls)
            documents = loader.load()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            docs = splitter.split_documents(documents)

            vectorstore = FAISS.from_documents(
                docs,
                embeddings
            )

            st.session_state.vectorstore = vectorstore

        st.sidebar.success("Documents Processed Successfully!")

# ==========================================================
# Question Box
# ==========================================================

query = st.text_input("Ask a Question")

# ==========================================================
# Answer Question
# ==========================================================

if query:

    if "vectorstore" not in st.session_state:
        st.warning("Please process URLs first.")

    else:

        retriever = st.session_state.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k":4}
        )

        docs = retriever.invoke(query)

        chunk_answers = []

        for doc in docs:

            answer = map_chain.invoke(
                {
                    "question": query,
                    "context": doc.page_content
                }
            )

            chunk_answers.append(answer)

        combined_answers = "\n\n".join(chunk_answers)

        final_answer = reduce_chain.invoke(
            {
                "question": query,
                "answers": combined_answers
            }
        )

        st.header("Answer")

        st.write(final_answer)