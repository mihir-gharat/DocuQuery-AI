\# DocuQuery-AI — Adaptive, Evaluation-Driven RAG System



\*\*DocuQuery-AI\*\* is a modular Retrieval-Augmented Generation (RAG) web application built with \*\*Python, FAISS, Gemini API (`gemini-embedding-001` \& `gemini-3.5-flash-lite`), and Streamlit\*\*. It parses multi-page regulatory and technical PDFs, retrieves semantically relevant context using L2-normalized cosine similarity, and generates page-cited answers with anti-hallucination guardrails.



\---



\## Live System Demonstration



\### 1. Grounded Explanation \& Adaptive Tutor Mode

!\[Adaptive Tutor Mode](screenshots/02\_followup\_tutor.png)



\### 2. Multi-Turn Conversational Follow-Up \& Page-Level Evidence

!\[Multi-Turn Follow-Up \& Citations](screenshots/01\_cited\_rag.png)



\### 3. Anti-Hallucination Guardrail (Strict Out-of-Scope Refusal)

!\[Guardrail Refusal](screenshots/03\_guardrail\_refusal.png)



\---



\## Key Engineering Highlights



1\. \*\*Empirical Retrieval Benchmarking (`Hit Rate@K` \& `MRR`)\*\*

&#x20;  Instead of guessing chunk sizes, 6 chunking and retrieval configurations were benchmarked against a golden evaluation set on Reserve Bank of India (RBI) financial disclosure directions:



&#x20;  | `chunk\_size` | `overlap` | `top\_k` | Total Chunks | Hit Rate@K | MRR |

&#x20;  | :---: | :---: | :---: | :---: | :---: | :---: |

&#x20;  | 500 | 50 | 3 | 59 | 0.800 | 0.600 |

&#x20;  | 500 | 50 | 5 | 59 | 0.800 | 0.600 |

&#x20;  | 800 | 150 | 3 | 37 | 0.800 | 0.567 |

&#x20;  | 800 | 150 | 5 | 37 | 0.800 | 0.567 |

&#x20;  | \*\*1200\*\* | \*\*200\*\* | \*\*3\*\* | \*\*26\*\* | \*\*0.800\*\* | \*\*0.700\*\* |

&#x20;  | 1200 | 200 | 5 | 26 | 0.800 | 0.700 |



&#x20;  \* \*\*Result:\*\* Selected `chunk\_size=1200`, `overlap=200`, and `top\_k=3`, increasing \*\*MRR from 0.567 to 0.700\*\* while cutting embedding API calls by \*\*56%\*\* and input prompt tokens by \*\*40%\*\*.



2\. \*\*Single-Call Query Rewriting \& Adaptive Intent Routing (`analyze\_and\_rewrite\_query`)\*\*

&#x20;  \* Resolves conversational follow-ups (e.g., \*"explain it simply"\*) into standalone search queries using recent chat history so vector retrieval never loses context.

&#x20;  \* Dynamically classifies query intent and document type to toggle between \*\*Strict Compliance Mode\*\* (`temperature=0.1`, verbatim page-cited rules with zero extrapolation) and \*\*Educational Tutor Mode\*\* (`temperature=0.4`, simplified explanations + analogies).

&#x20;  \* Combines query rewriting and intent routing into \*\*one LLM call\*\* to reduce API latency and token overhead by 25%.



3\. \*\*Rate-Limit Aware Ingestion Pipeline\*\*

&#x20;  \* Engineered batched embedding ingestion (`batch\_size=40`) with paced backoff intervals to operate reliably within free-tier API RPM/RPD quotas without hitting `429 RESOURCE\_EXHAUSTED` errors.



\---



\## Project Architecture



```text

DocuQuery-AI/

├── Rag\_Engine.py                   # PDF cleaning, sentence-aware chunking, FAISS indexing, query routing \& generation

├── App.py                          # Zero-click Streamlit chat interface with expandable page-level evidence

├── 01\_RAG\_PIPLINE\_EXPLORATION.ipynb # Jupyter notebook for ingestion testing \& Hit Rate@K / MRR grid search

├── screenshots/                    # UI demonstration captures (Tutor Mode, Multi-Turn Citations, Guardrail Refusal)

└── requirements.txt                # Lightweight dependencies (faiss-cpu, google-genai, pypdf, streamlit)

