import os
import streamlit as st
import fitz  
import faiss
import io
import numpy as np
from sentence_transformers import SentenceTransformer
from llama_cpp import Llama



EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
LLM = Llama(
    model_path="./models/mistral-7b-instruct-v0.1.Q4_K_M.gguf",
    n_ctx=4096,
    n_threads=6,
    use_mlock=True
)


def generate_answer_llama(context, question):
    prompt = f"""You are a helpful assistant. Use the following context to answer the question.

Context:
{context}

Question: {question}

Answer:"""
    output = LLM(prompt, max_tokens=512, stop=["</s>"])
    return output["choices"][0]["text"].strip()


def simple_chunk_text(text, chunk_size=500):
    """Splits text into chunks of approx `chunk_size` characters without cutting off mid-sentence."""
    sentences = text.split(". ")
    chunks = []
    current_chunk = ""
    for sentence in sentences:
        if len(current_chunk) + len(sentence) < chunk_size:
            current_chunk += sentence + ". "
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence + ". "
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks


def extract_text_from_pdfs(pdf_files):
    texts = []
    sources = []
    for pdf_file in pdf_files:
        pdf_bytes = pdf_file.read()
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for i, page in enumerate(doc):
            text = page.get_text()
            if text.strip():
                chunks = simple_chunk_text(text)
                texts.extend(chunks)
                sources.extend([f"{pdf_file.name} - Page {i+1}"] * len(chunks))
    return texts, sources


def build_faiss_index(texts):
    embeddings = EMBED_MODEL.encode(texts)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return index, embeddings



st.set_page_config(page_title="AI PDF Tool", layout="wide")
st.title("AI PDF Tool")

pdf_files = st.file_uploader("Upload PDF file(s)", type=["pdf"], accept_multiple_files=True)

if pdf_files:
    with st.spinner("Extracting text"):
        texts, sources = extract_text_from_pdfs(pdf_files)
        index, _ = build_faiss_index(texts)

    query = st.text_input("Ask anything")

    if query:
        with st.spinner("..."):
            query_embedding = EMBED_MODEL.encode([query])
            D, I = index.search(np.array(query_embedding), k=3)

            context = "\n\n".join([texts[i] for i in I[0]])
            source_info = "\n".join([sources[i] for i in I[0]])

            answer = generate_answer_llama(context, query)

            if st.checkbox("Show retrieved context"):
                st.subheader("Context:")
                st.markdown(f"```\n{context}\n```")

            st.subheader("Source:")
            st.markdown(source_info)

            st.subheader("Answer:")
            st.markdown(answer)
else:
    st.info("Upload files.")
