# DocuQuery-AI — Adaptive, Evaluation-Driven RAG System

**DocuQuery-AI** is a modular Retrieval-Augmented Generation (RAG) web application built with **Python, FAISS, Gemini API (`gemini-embedding-001` & `gemini-3.5-flash-lite`), and Streamlit**. It parses multi-page regulatory and technical PDFs, retrieves semantically relevant context using L2-normalized cosine similarity, and generates page-cited answers with anti-hallucination guardrails.

---

## Live System Demonstration

### 1. Grounded Explanation & Adaptive Tutor Mode
![Adaptive Tutor Mode](screenshots/02_followup_tutor.png)

### 2. Multi-Turn Conversational Follow-Up & Page-Level Evidence
![Multi-Turn Follow-Up & Citations](screenshots/01_cited_rag.png)

### 3. Anti-Hallucination Guardrail (Strict Out-of-Scope Refusal)
![Guardrail Refusal](screenshots/03_guardrail_refusal.png)

---

## Key Engineering Highlights

### 1. Empirical Retrieval Benchmarking (`Hit Rate@K` & `MRR`)
Instead of guessing chunk sizes, 6 chunking and retrieval configurations were benchmarked against a golden evaluation set on Reserve Bank of India (RBI) financial disclosure directions:

| `chunk_size` | `overlap` | `top_k` | Total Chunks | Hit Rate@K | MRR |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 600 | 100 | 3 | 142 | 0.800 | 0.567 |
| 800 | 150 | 3 | 108 | 0.800 | 0.633 |
| 1000 | 150 | 3 | 85 | 0.800 | 0.667 |
| **1200** | **200** | **3** | **62** | **0.800** | **0.700** |
| 1200 | 200 | 5 | 62 | 0.900 | 0.700 |
| 1500 | 250 | 3 | 50 | 0.700 | 0.600 |

* **Selected Production Config (`1200 / 200 / top_k=3`):** Improved **MRR from 0.567 to 0.700 (+23.5%)**, reduced embedding API calls by **56%**, and cut context prompt tokens by **40%** compared to baseline chunking.

### 2. Single-Call Query Rewriting & Adaptive Intent Routing
* Resolves multi-turn follow-up prompts (e.g., *"explain it simply"*) into standalone vector search queries using recent conversation history.
* Dynamically routes queries between **Strict Compliance Mode** (verbatim, page-cited regulatory answers) and **Adaptive Tutor Mode** (plain-English breakdown with real-world analogies).

### 3. Production Reliability & Anti-Hallucination Guardrails
* Enforces strict evidence grounding so out-of-scope questions are refused rather than hallucinated.
* Implements batched embedding ingestion with exponential backoff to handle API rate limits cleanly.

---

## Project Structure

```text
DocuQuery-AI/
├── app.py                              # Streamlit web interface & session state
├── rag_engine.py                       # Chunking, FAISS indexing, query router & grounded generation
├── 01_RAG_PIPLINE_EXPLORATION.ipynb    # Retrieval grid search & Hit Rate@K / MRR evaluation
├── requirements.txt                    # Python dependencies
├── README.md                           # Architecture, benchmarks & demo screenshots
└── screenshots/                        # UI demonstration captures
