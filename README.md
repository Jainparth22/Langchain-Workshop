# FinSight AI

Ask questions about financial documents. A LangGraph workflow plans the search, retrieves passages, writes a cited answer using tools, has a second model check it, and tells you how far to trust it. You can watch each step as it runs.

The bundled sample reports describe **fictional companies**. This is a demonstration project: it is not hosted, not load tested and not investment advice.

![The web app answering a follow-up question. The agent trace shows the number check sending the draft back, and the retry using the calculator.](docs/screenshot.png)

*A real run on the fictional samples. The last bullet of the answer is the model's own interpretation: the critic let it through, which is one of the limits below.*

## What it does

- **Agent graph** with a planner, a tool-using analyst and a critic that can send the work back once.
- **Tools:** a safe calculator and a repeat document search.
- **Hybrid retrieval:** BM25 and FAISS, fused by Reciprocal Rank Fusion, then a cross-encoder reranker.
- **Small-to-big context:** small chunks are searched, and the model receives the whole section they came from (up to 2,400 characters), so a split table arrives complete.
- **Trust status** on every answer: `verified`, `needs_review`, `unverified`, `rejected`, `no_evidence`, `blocked` or `error`.
- **Web app:** live agent trace, sources, saved chats, document upload and delete.
- **Memory:** follow-up questions are rewritten using recent turns; chats persist in SQLite.
- **Caching:** embeddings are computed once; verified answers are reused until your documents change.
- **Access control:** API keys, per-key data isolation, rate limits, upload limits, optional read-only public demo.
- **Fallback:** Groq, then OpenAI, then Ollama, tried at call time (those you configure).
- **Evaluation:** an offline retrieval benchmark and optional RAGAS scoring.

## How a question flows

```
input_guard ─┬─ blocked ─────────────────────────────────► END
             └► router ─► researcher ─┬─ nothing found ─► output_guard ─► END
                              ▲       └► responder ◄──► tools: calculate, search_documents
                              │              │
                              │           critic ─┬─ accept ─► output_guard ─► END
                              └─── revise ◄───────┘   (at most MAX_REVISIONS times)
```

| Step | Uses a language model? | Job |
|---|---|---|
| input_guard | No | Block obvious injection attempts and personal identifiers |
| router | Small model | Rewrite the question, rate complexity (1–3), write search queries |
| researcher | No | Hybrid retrieval and reranking; 3, 5 or 7 passages by complexity |
| responder | Large model | Write a cited answer, calling tools if needed (at most 3 rounds) |
| critic | Small model | PASS, NEEDS_REVISION or FAIL, with unsupported claims |
| output_guard | No | Check every figure against the sources; set the status |

Two rules matter:

- **Fail closed.** If the critic errors or replies with something unreadable, the answer is `unverified`, never `verified`.
- **Two checks.** A figure that appears in no source or calculation sends the answer back for revision, and is flagged if it survives, even when the critic passes it.

## Run it

Needs Python 3.12 and about 2 GB of free RAM. The first run downloads two small models from Hugging Face.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # Linux/macOS: cp .env.example .env
```

In `.env`, set `API_KEYS` (any 16+ character secret of your own) and `GROQ_API_KEY` ([free key](https://console.groq.com/)). Then:

```bash
uvicorn app.api.main:create_app --factory
```

Open http://localhost:8000, sign in with your `API_KEYS` value, click **Load sample reports** and ask a question. API docs are at `/docs`.

Without a model key the app still indexes and searches, and says that no model answered.

Docker: `docker compose up -d --build`. Hosting: [docs/DEPLOY.md](docs/DEPLOY.md).

## API

All endpoints except `/`, `/health` and `/docs` need the `X-API-Key` header.

| Method | Path | Purpose |
|---|---|---|
| POST | `/chat` | Answer a question: `{"query": "...", "session_id": "optional"}` |
| POST | `/chat/stream` | Same, as server-sent events: one per agent step, then the result |
| POST | `/search` | Retrieval only (`bm25`, `dense`, `hybrid`, `hybrid_rerank`) |
| GET, DELETE | `/documents`, `/documents/{id}` | List and remove documents |
| POST | `/ingest/file` | Upload PDF, DOCX, CSV, TXT or MD |
| POST | `/ingest/directory` | Index the server's inbox folder (`INBOX_DIR`) |
| POST | `/ingest/samples` | Index the sample reports |
| GET | `/sessions`, `/sessions/{id}/history` | List chats; one chat with its sources and status |
| POST, DELETE | `/sessions/new`, `/sessions/{id}` | Create and delete chats |
| POST | `/evaluate` | RAGAS scores for up to 5 samples (optional install) |
| GET | `/stats`, `/health` | Counters and health |

## Retrieval benchmark

24 hand-written questions over the two sample reports (24 chunks), with the real models on a laptop CPU. Reproduce with `python -m scripts.eval_retrieval`.

| Mode | hit@1 | hit@3 | hit@5 | MRR@5 |
|---|---|---|---|---|
| BM25 only | 0.46 | 0.79 | 0.88 | 0.62 |
| Dense only | 0.58 | 0.79 | 0.88 | 0.70 |
| Hybrid (RRF) | 0.50 | 0.71 | 0.83 | 0.62 |
| Hybrid + reranker | 0.79 | 1.00 | 1.00 | 0.89 |

How to read this:

- This is a **very small** set: one question is about 4 points. It does not show how the system does on real filings.
- Fusion alone scored **below** dense search here. The reranker is what makes the difference, at roughly 0.5 to 0.8 s per query on CPU.
- An earlier version of the new chunker scored 0.33 hit@3 with reranking, because most chunks did not say which company they came from. Adding the document title and section to each chunk, recognising more headings, and accepting both ways of writing a revenue figure gave the numbers above. These changes were made after seeing the questions, so treat the figures as development results, not held-out ones.

### Reworded questions

30 further questions ([`data/eval/heldout_questions.json`](data/eval/heldout_questions.json)) were written after the retrieval code was finished and before it was run on them. They avoid the reports' own wording ("bottom-line earnings" for net income). Reproduce with `python -m scripts.eval_retrieval --questions data/eval/heldout_questions.json`.

| Mode | hit@1 | hit@3 | hit@5 | MRR@5 |
|---|---|---|---|---|
| BM25 only | 0.23 | 0.53 | 0.63 | 0.39 |
| Dense only | 0.47 | 0.73 | 0.87 | 0.61 |
| Hybrid (RRF) | 0.37 | 0.80 | 0.87 | 0.58 |
| Hybrid + reranker | 0.73 | 0.80 | 0.90 | 0.78 |

- With the reranker, hit@3 falls from **1.00 on the development questions to 0.80** here. Some of that is the harder wording and some is that the first set influenced the chunker; this test cannot separate the two.
- The reranker still puts the right passage first far more often than the other modes. At three or five passages it is no better than plain fusion on this set.
- Word matching suffers most from rewording, as expected.
- The questions were written by an AI assistant that could read the reports, over the same two fictional documents. They test rewording, not new documents.

## Live check

One run on 2026-11-29 with Groq's `gpt-oss-120b` and `gpt-oss-20b`, via `python -m scripts.eval_answers --ragas`:

- 5 of 5 answers contained the expected text, including a calculator-derived growth rate and a "not in the documents" case.
- 1,700 to 4,200 tokens and 2 to 6 seconds per question without a revision. One question that needed a revision took about 14,000 tokens and 13 seconds.
- RAGAS on 4 of them: faithfulness 1.00, answer relevancy 0.88, context precision 0.85, context recall 1.00.

This shows that the pipeline works, **not** how accurate it is: the questions are few and easy, it is a single run, and the judge is from the same model family as the writer.

This run was made before the last change, which lets the number check trigger a revision.

Seen in live use: the model sometimes does small arithmetic itself instead of calling the calculator. The number check catches this and asks for a revision.

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The tests use fake models, so they need no key and no download. They cover the graph, tools, revision limit, fail-closed critic, memory, caching, access control, uploads and the public demo. CI also builds the Docker image and checks retrieval inside the running container.

## Limits

- The guards are pattern rules. They can be rephrased around; they are not a security boundary.
- Text in an uploaded document can try to steer the model. It is marked as data and the tools only read, which limits the damage but does not prevent a wrong answer.
- The number check confirms a figure exists in the evidence, not that it is used for the right thing.
- The critic is a language model and can be wrong. In live use it passed interpretive sentences that the sources do not state.
- A revision roughly multiplies the token cost, and free-tier limits can make it wait.
- Indexes are held in memory per process; run one worker. Rate limits and demo caps are also per process and reset on restart.
- No scanned-PDF OCR, and PDF tables lose their layout.
- API keys are the only identity: no user accounts, no key rotation.
- The upload size is checked after the server has received the file; put a request size limit on the proxy too.

## What the earlier version got wrong

The previous version of this repository described features that did not work. Among other things: uploaded documents were invisible to chat until a restart; the second message in a chat crashed; the input guard did not stop anything; a failed critic reported PASS; RAGAS evaluation could not succeed; the default model had been retired; and the README showed sample scores and benchmark claims that no code produced. All were removed or rebuilt.

## Layout

```
app/agents/      graph, prompts, tools, reply parsing
app/retrieval/   BM25 + FAISS + rank fusion, local models, embedding cache
app/ingestion/   loaders and chunking
app/guardrails/  input rules, output trust checks
app/services/    one chat turn: cache, graph, history
app/storage/     SQLite
app/api/         FastAPI app, routes, auth and limits
app/static/      web page (plain HTML, CSS, JavaScript)
scripts/         retrieval and answer evaluation
tests/
```
