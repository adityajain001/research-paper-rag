# Multi-Paper Research RAG

A multi-paper Retrieval-Augmented Generation (RAG) system for asking natural-language questions across a collection of research papers.

The system retrieves candidate passages with BM25, reranks them against the question with a MiniLM cross-encoder, and prompts an LLM to answer with paper and page citations.

The project includes both a command-line pipeline and a Streamlit web application where users can upload their own PDFs and query them directly.

## Live Demo

https://multi-paper-rag.streamlit.app
---

## Features

- Upload multiple research papers in PDF format
- Page-aware PDF text extraction using PyMuPDF
- Overlapping text chunking with paper and page metadata
- BM25 keyword search across uploaded papers
- MiniLM cross-encoder reranking of up to 20 candidates
- Three selected passages per answer prompt
- LLM-based answer generation through OpenRouter
- Paper and page citations in generated answers
- Streamlit web interface for interactive querying
- Session-based reuse of processed chunks and the BM25 index
- Retrieval evaluation using Recall@K

The pipeline is domain-agnostic and can be used with research papers from different fields. The expanded benchmark covers 12 papers in three collections.

---

## Architecture

```text
User uploads PDFs
        ↓
PyMuPDF text extraction
        ↓
Page-aware overlapping chunking
        ↓
BM25 keyword search (up to 20 candidates)
        ↓
MiniLM cross-encoder reranking
        ↓
Three passages with source metadata
        ↓
Context + question prompt
        ↓
LLM through OpenRouter
        ↓
Grounded answer
        ↓
Paper + page citations
```

For the Streamlit application, processed chunks and the BM25 index are stored in session state so that asking additional questions over the same uploaded papers does not require reprocessing the entire corpus.

---

## Applied evaluation

The 200-case benchmark spans 12 papers across two robotics collections and
one language-model collection. It includes 140 answerable questions and 60
paired evidence-withholding controls. Retrieval here measures whether labeled
supporting passages reach the final context.

| Configuration | Scope | Complete evidence in the final three |
| --- | --- | ---: |
| Original cosine top 3 | Single-paper questions | 9/60 |
| BM25 top 20 + cross-encoder | Single-paper questions | 36/60 |
| Original cosine top 3 | All answerable questions | 9/140 |
| BM25 top 20 + cross-encoder | All answerable questions | 41/140 |
| Mixed pool, global reranking | Two-part cross-paper questions | 3/80 |
| Same mixed pool, per-part reranking and reserved slots | Two-part cross-paper questions | 21/80 |

The per-part experiment used benchmark-supplied subquestions. The app uses
whole-question BM25 and reranking. See the [candidate sweep](https://github.com/adityajain001/research-paper-rag/actions/runs/47703189556)
and [cross-paper experiment](https://github.com/adityajain001/research-paper-rag/actions/runs/47705213544).

### Answer quality with the shipped retrieval configuration

I ran 40 cases with BM25 top 20, MiniLM reranking to three passages, and
the pinned Nemotron model. I judged the returned answers against the supplied
passages and expected claims. Some claims reuse earlier benchmark facts.

| Measure | Passed / scored |
| --- | ---: |
| Correctness on answerable questions | 11/20 |
| Fully grounded substantive answers | 18/23 |
| Supported partial answer with an explicit gap | 5/9 |
| Abstention on missing-evidence controls | 7/7 |

Four of the 40 cases were unscored after timeouts or rate limits, including
three of the ten missing-evidence controls. All nine correctness misses
received incomplete context. In three, the model substituted evidence about
the wrong dataset, task, or component. These results establish an exploratory
baseline. Text-anchor coverage can miss valid paraphrases.

Use the **Answer quality contexts** workflow to generate the inputs on a
GitHub runner, then download the small JSON artifact. To generate a batch
with the pinned model, run the command below. The checkpoint records results
and API failures, and a later batch resumes from it.

```bash
python src/answer_quality_batch.py --cases answer-quality-contexts.json \
  --checkpoint answer-quality-run.json --stage answer --budget 40
```

The scores above came from direct review. A separate `--stage grade` is
available for model-based grading and uses additional OpenRouter requests.

### Historical cosine baseline

The original four-paper experiment measured whether the expected paper
appeared in the results. It found the right paper for 16/20 questions at
rank 1 and 20/20 at rank 3. The passage-level numbers above use a stricter
measure of whether the selected passage provides the evidence.

---

## Example

Recorded output from an earlier model configuration.

Question:

```text
How does Neural MP perform motion planning around obstacles?
```

Example output:

```text
Status Code: 200
Model name: nvidia/nemotron-3-super-120b-a12b:free

Answer:
Neural MP carries out motion planning by executing a learned neural policy
in a closed-loop fashion, continually observing the environment and issuing
motion commands step-by-step. When faced with dynamic obstacles, it refines
its policy online with single-step test-time optimization, allowing it to
adjust its trajectory to avoid collisions while still progressing toward
the goal【Neural_MP, Page 7】.
```

---

## Streamlit Web App

The web interface allows users to upload their own research papers instead of manually placing PDFs inside the project directory.

The workflow is:

```text
Upload PDFs
    ↓
Process and embed papers
    ↓
Enter a question
    ↓
Retrieve relevant chunks
    ↓
Generate grounded answer
    ↓
Display answer with citations
```

When the uploaded paper set remains unchanged, the application reuses the existing chunks and embeddings across questions.

If papers are added or removed, the corpus and embeddings are rebuilt for the new set of documents.

---

## Project Structure

```text
research-paper-rag/
│
├── src/
│   ├── app.py          # Streamlit web application
│   ├── main.py         # Command-line RAG pipeline
│   ├── ingest.py       # PDF extraction, chunking, and embeddings
│   └── rag.py          # Retrieval, prompt construction, and generation
│
├── data/               # Local research PDFs (not committed)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/adityajain001/research-paper-rag.git
cd research-paper-rag
```

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

---

## OpenRouter Setup

The generation model is accessed through the OpenRouter API. The app, CLI, and starter evals default to `nvidia/nemotron-3.5-lightning:free`.

For local use, create a `.env` file in the project root:

```text
OPENROUTER_API_KEY=your_api_key_here
```

The `.env` file is excluded from Git and should never be committed to the repository.

---

## Run the Web App

Start the Streamlit application:

```bash
streamlit run src/app.py
```

Then upload one or more PDF research papers through the browser interface and ask questions about them.

---

## Run the Command-Line Version

Place research PDFs inside the `data/` directory and run:

```bash
python src/main.py
```

The command-line application will process the papers and prompt you to enter a question.

---

## Tech Stack

- Python
- Streamlit
- PyMuPDF
- SentenceTransformers
- `cross-encoder/ms-marco-MiniLM-L6-v2` for reranking
- `all-MiniLM-L6-v2` for the historical cosine benchmark
- scikit-learn
- OpenRouter API
- LLM-based grounded generation

---

## Current Limitations

- Character-based chunking rather than structure-aware or token-aware chunking
- Keyword search can miss paraphrases with little token overlap
- Generated answers depend on the quality of retrieved context
- PDF text extraction quality depends on the structure and encoding of the uploaded document
- No persistent document storage; uploaded papers are intended for the active application session
- No conversational memory between questions

---

## Possible Future Improvements

- Token-aware or semantic chunking
- Vector database integration for larger document collections
- More detailed passage-level retrieval evaluation
- Automated answer-quality evaluation
- Support for additional document formats
- Conversational follow-up questions
## Starter RAG evaluation

Run from the repository root with the four evaluation PDFs in `data/`
(`factr.pdf`, `VIPRA.pdf`, `ManipGen.pdf`, and `Neural_MP.pdf`).

```bash
python src/evaluate_starter.py --output starter-eval-results.json
```

Use `--retrieval-only` for a local run, `--data` for another corpus directory,
and `--model` or `--judge-model` to override the CLI model. Full runs use
the configured OpenRouter key and send the passages to the answer model
and the judge. Each valid response is graded independently from retrieval.
The default judge uses the same model configuration as the CLI. Use a
different judge model or review the saved traces for a second opinion.

- **Retrieval coverage** measures how many labeled facts and complete
  questions have a matching evidence passage at ranks 1, 3, and 5.
  Matching uses normalized text anchors within the labeled source paper.
  Paraphrases outside the annotated alternatives may be missed.
- **Answer correctness** checks expected facts on corpus-answerable
  questions and breaks results down by whether top-3 retrieval found
  all annotated evidence.
- **Grounding** checks whether claims have support and citations in the
  exact supplied context. Pure abstentions are excluded from this score.
- **Abstention** checks that the answer acknowledges missing evidence
  and answers any supported part. Missing controls remove the source
  paper from retrieval. The partial control also removes one source,
  then supplies a verified passage for the remaining part if retrieval
  missed it. The trace records actual retrieval and prompt coverage.

The JSON includes the requested and resolved models, corpus checksums,
ranked passages, supplied context, answers, grades, and request errors.
Scores include both passes and graded cases. A zero denominator means
the check had no gradable response. The command exits nonzero if an
answer or grading request fails. The separate `src/evaluate.py` benchmark
continues to measure paper-level recall.

## 200-case benchmark

The eight-case command above remains the smoke test. Use `--benchmark`
to evaluate one of three disjoint four-paper collections.

| Collection | Single-paper | Cross-paper | Source withheld | Partial evidence | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| `original-robotics` | 20 | 26 | 10 | 10 | 66 |
| `robotics-transfer` | 20 | 27 | 10 | 10 | 67 |
| `language-models` | 20 | 27 | 10 | 10 | 67 |
| Total | 60 | 80 | 30 | 30 | 200 |

The 200 cases contain 140 distinct question texts. The 60 controls
repeat an existing question with a source withheld. Partial controls
supply a verified passage if the retriever misses the remaining fact.
The traces include both what retrieval returned and what generation
received. Cross-paper cases pair two independently labeled subquestions,
so they test finding and answering both parts. They do not test
inference that depends on connecting one intermediate answer to another.

Use the original four PDFs in `data/` for `original-robotics`. For
the new collections, use separate directories with the following PDFs
and exact filenames. Each directory should contain just its four PDFs.

| Collection | Filename | Source |
| --- | --- | --- |
| `robotics-transfer` | `RT1.pdf` | [RT-1](https://arxiv.org/pdf/2212.06817v2) |
| `robotics-transfer` | `RT2.pdf` | [RT-2](https://arxiv.org/pdf/2307.15818v1) |
| `robotics-transfer` | `Octo.pdf` | [Octo](https://arxiv.org/pdf/2405.12213v2) |
| `robotics-transfer` | `OpenVLA.pdf` | [OpenVLA](https://arxiv.org/pdf/2406.09246v3) |
| `language-models` | `BERT.pdf` | [BERT](https://arxiv.org/pdf/1810.04805v2) |
| `language-models` | `T5.pdf` | [T5](https://arxiv.org/pdf/1910.10683v4) |
| `language-models` | `GPT3.pdf` | [GPT-3](https://arxiv.org/pdf/2005.14165v4) |
| `language-models` | `GPT4.pdf` | [GPT-4](https://arxiv.org/pdf/2303.08774v6) |

```bash
python src/evaluate_starter.py --benchmark original-robotics --data data \
  --retrieval-only --output original-robotics.json
python src/evaluate_starter.py --benchmark robotics-transfer --data /path/to/robotics-transfer \
  --retrieval-only --output robotics-transfer.json
python src/evaluate_starter.py --benchmark language-models --data /path/to/language-models \
  --retrieval-only --output language-models.json
```

Omit `--retrieval-only` to score generation with the pinned model and
judge. Use `--offset` and `--limit` to run smaller batches within your
OpenRouter quota. A full generation and grading pass can use up to 400
API calls. Each report records passage coverage, source PDF hashes, and
reference pages for the facts. Treat cross-paper and single-paper
coverage separately. The withheld-source controls exercise abstention
under defined evidence gaps. They do not estimate how often evidence
is missing in real user uploads.

### Run on GitHub Actions

Open **Actions → RAG benchmark → Run workflow**. Run all collections for
a 200-case cosine-baseline retrieval report, or choose one collection. GitHub-hosted
runners download the public PDFs and the embedding model for each run.
The JSON reports appear under **Artifacts** for 14 days, and the source
PDFs stay on the temporary runner. The original robotics collection
uses public arXiv editions in the hosted run. Report hashes distinguish
those editions from local PDFs.

For answer correctness, grounding, and abstention, add an
`OPENROUTER_API_KEY` repository Actions secret and enable `generation`.
Choose a collection and a small `limit`, then advance `offset`
to continue within your OpenRouter quota. Keep retrieval-only mode
selected when you do not need model calls.
