
import os
import uuid
import fitz
import streamlit as st

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from langchain_chroma import Chroma


# 1. Page Configuration
st.set_page_config(
    page_title="RAG Based Document Chatbot",
    page_icon="📚",
    layout="wide"
)

st.title("AI-Powered Document Chatbot")
st.write("Upload one PDF and ask questions about its content.")



# 2. Load Gemini API Key
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("Gemini API key not found! Check your .env file.")
    st.stop()



# 3. Initialize AI Models
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=api_key
)


llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
    temperature=0.3
)




# 4. Extract Text From One PDF
def load_pdf(pdf_bytes, filename):

    documents = []

    pdf_document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    try:
        for page_number, page in enumerate(pdf_document):

            text = page.get_text("text")

            if text.strip():

                document = Document(
                    page_content=text,
                    metadata={
                        "page": page_number,
                        "source": filename
                    }
                )

                documents.append(document)

    finally:
        pdf_document.close()

    return documents



# 5. Split PDF Text Into Chunks
def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    return chunks



# 6. Create Vector Database
def create_vector_database(chunks):

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=f"document_{uuid.uuid4().hex}"
    )

    return vector_db



# 7. Retrieve Relevant Documents
def retrieve_documents(vector_db, question):

    retriever = vector_db.as_retriever(
        search_kwargs={"k": 4}
    )

    relevant_docs = retriever.invoke(question)

    return relevant_docs



# 8. Generate Answer Using Gemini
def generate_answer(question, documents):

    context = "\n\n".join(
        [
            f"Page {doc.metadata['page'] + 1}: "
            f"{doc.page_content}"
            for doc in documents
        ]
    )

    prompt = ChatPromptTemplate.from_template("""
    You are an AI document assistant.

    Answer the question using ONLY the
    provided PDF document context.

    If the answer is not available, say:
    "I couldn't find this information in the PDF."

    IMPORTANT:
    - Return only the answer text.
    - Do not return JSON.
    - Do not include SVG, signatures, metadata or extra fields.
    - Use simple Markdown formatting.
    - Use bullet points when needed.

    Context:
    {context}

    Question:
    {question}
    """)

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": question
    })

    # Extract only text from Gemini response
    answer = response.content

    if isinstance(answer, list):
        answer = "\n".join(
            item["text"]
            for item in answer
            if isinstance(item, dict) and item.get("type") == "text"
        )

    return str(answer).strip()




# 9. PDF Upload Section
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)



# 10. Process PDF
if uploaded_file:

    st.info(f"Selected PDF: {uploaded_file.name}")

    if st.button("Process PDF", type="primary"):

        with st.spinner("Reading and processing your PDF..."):

            try:

                pdf_bytes = uploaded_file.getvalue()

                documents = load_pdf(
                    pdf_bytes,
                    uploaded_file.name
                )

                if not documents:
                    st.error(
                        "No readable text found. "
                        "This PDF may contain scanned images."
                    )
                    st.stop()

                chunks = split_documents(documents)

                vector_db = create_vector_database(chunks)

                st.session_state["vector_db"] = vector_db
                st.session_state["pdf_name"] = uploaded_file.name

                st.success("PDF processed successfully!")

                st.write("Total Pages:", len(documents))
                st.write("Total Text Chunks:", len(chunks))

            except Exception as e:

                st.error(f"Error processing PDF: {e}")



# 11. Ask Questions
if "vector_db" in st.session_state:

    st.divider()

    st.subheader("Ask Questions About Your PDF")

    st.caption(
        f"Currently loaded: {st.session_state['pdf_name']}"
    )

    with st.form("question_form"):

        question = st.text_input(
            "Enter your question",
            placeholder="Example: What is this document about?"
        )

        submit_question = st.form_submit_button(
            "Ask Question"
        )

    if submit_question:

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            with st.spinner("Finding the answer..."):

                try:

                    vector_db = st.session_state["vector_db"]

                    relevant_docs = retrieve_documents(
                        vector_db,
                        question
                    )

                    if not relevant_docs:

                        st.warning(
                            "No relevant information found."
                        )

                    else:

                        answer = generate_answer(
                            question,
                            relevant_docs
                        )

                        st.subheader("Answer")

                        st.write(answer)

                        # Display source pages
                        source_pages = sorted(
                            set(
                                doc.metadata["page"] + 1
                                for doc in relevant_docs
                            )
                        )

                        st.subheader("Source Pages")

                        st.write(
                            ", ".join(
                                str(page)
                                for page in source_pages
                            )
                        )

                except Exception as e:

                    st.error(f"Error generating answer: {e}")
