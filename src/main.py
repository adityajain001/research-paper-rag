from ingest import load_corpus
from keyword_retrieval import BM25Index, load_reranker
from rag import DEFAULT_MODEL, build_context, build_prompt, generate_answer
import os
from dotenv import load_dotenv

if __name__ == "__main__":
    all_chunks = load_corpus('data')
    if not all_chunks:
        raise SystemExit("No readable PDF text was found in data.")
    index = BM25Index(all_chunks)

    query = input('Ask a question: ')

    candidates = index.candidates(query)
    if not candidates:
        raise SystemExit("I couldn’t find a passage matching this question in the PDFs.")
    top_indices = index.rerank(query, candidates, load_reranker())

    context = build_context(top_indices, all_chunks)

    prompt = build_prompt(context, query)

    llm_model = DEFAULT_MODEL

    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")

    status_code, model_name, answer = generate_answer(prompt, llm_model, api_key)

    print(f"Status Code: {status_code}")
    print(f"Model name: {model_name}")
    print("Answer:")
    print(answer)
