import streamlit as st
import os 
from dotenv import load_dotenv
load_dotenv()
from PyPDF2 import PdfReader 
import google.generativeai as genai

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document # to store text and metadata
from langchain_text_splitters import CharacterTextSplitter # to split text into smaller chunks
from langchain_community.vectorstores import FAISS # to store embedded data and perform similarity search

key=os.getenv("GENAI_API_KEY")
genai.configure(api_key=key)
model=genai.GenerativeModel("gemini-2.5-flash")

def load_model():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

st.set_page_config(page_title="RAG Demo", page_icon=":books:")
st.title("RAG Demo with Gemini 2.5 Flash and FAISS")
st.subheader("Upload a PDF document and ask questions about its content")
with st.spinner("Loading model..."):
    embedding_model = load_model()

raw_text = ""
uploader_file = st.file_uploader("Upload a PDF file", type=["pdf"], key="pdf_uploader")

if uploader_file:
    pdf = PdfReader(uploader_file)
    for page in pdf.pages:
        raw_text += page.extract_text()
    
    if raw_text.strip():
        doc = Document(page_content=raw_text)
        splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunk_text = splitter.split_documents([doc])
        
        vector_db = FAISS.from_texts([i.page_content for i in chunk_text], embedding_model)
        retrieve = vector_db.as_retriever()
        
        st.success("PDF processed and indexed successfully! You can now ask questions about the document.")
        query = st.text_input("Ask a question about the document:")
        if query:
            with st.spinner("Generating answer..."):
                relevant_data = retrieve.invoke(query)
                content = '\n\n'.join([i.page_content for i in relevant_data])
                prompt = f"Answer the question based on the following content:\n\n{content}\n\nQuestion: {query}\nAnswer:"
                
                response = model.generate_content(prompt)
                st.markdown(f"**Answer:** {response.text}")
    else:
        st.warning("Please upload a PDF file to process.")
else:
    st.warning("Please upload a PDF file to process.")