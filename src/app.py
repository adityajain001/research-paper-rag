import streamlit as st
from ingest import chunking_uploaded_pdf
from rag import DEFAULT_MODEL, build_context, build_prompt, generate_answer
from keyword_retrieval import BM25Index, load_reranker
import os
from dotenv import load_dotenv

@st.cache_resource
def get_reranker():
    return load_reranker()

st.title("Multi-Paper Research Assistant")

st.write(
    "Ask questions across multiple research papers using RAG. "
    "Upload your PDFs, and the app will retrieve relevant passages "
    "across the collection and generate answers with paper and page citations."
)

st.caption(
    "PDFs are processed for the current session. "
    "Text-based/searchable PDFs work best."
)

uploaded_files = st.file_uploader(
    "Upload research papers",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:
    current_files = [file.name for file in uploaded_files]
    file_ids = [file.file_id for file in uploaded_files]

    if "bm25_index" not in st.session_state or file_ids != st.session_state.get("processed_file_ids"):
        with st.spinner("Processing papers..."):
            all_chunks = []
            for file in uploaded_files:
                chunk_list   = chunking_uploaded_pdf(file, file.name)
                if not chunk_list:
                    st.warning(
                        f"Could not extract readable text from {file.name}. "
                        "Please upload a text-based/searchable PDF."
                    )
                    continue
                all_chunks.extend(chunk_list)
            if all_chunks:
                st.session_state["all_chunks"] = all_chunks
                st.session_state["processed_file_ids"] = file_ids
                st.session_state["bm25_index"] = BM25Index(all_chunks)
                
            else:
                st.session_state.pop("all_chunks", None)
                st.session_state.pop("bm25_index", None)
    if "all_chunks" in st.session_state:
        st.success(
            f"{len(current_files)} paper(s) ready — "
            f"{len(st.session_state['all_chunks'])} chunks indexed"
        )
            
        query = st.text_input("Ask a question about your papers")

        ask_button = st.button("Ask")

        if ask_button and query:
            index = st.session_state["bm25_index"]
            candidates = index.candidates(query)
            if not candidates:
                st.info("I couldn’t find a passage matching this question in the uploaded PDFs.")
                st.stop()
            top_indices = index.rerank(query, candidates, get_reranker())
            context = build_context(top_indices,st.session_state["all_chunks"])
            
            prompt = build_prompt(context, query)
            
            llm_model = DEFAULT_MODEL
            
            load_dotenv()
            api_key = os.getenv("OPENROUTER_API_KEY")
            if not api_key:
                api_key = st.secrets["OPENROUTER_API_KEY"]
            
            status_code, model_name, answer = generate_answer(prompt, llm_model, api_key)
            if status_code == 200:
                st.subheader("Answer:")
                st.markdown(answer)

            else:
                st.error("Failed to generate an answer.")
    else:
        st.error("No readable text could be extracted from the uploaded PDFs.")
    