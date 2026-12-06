import re
import time
import faiss
from google import genai
from google.genai import types
import numpy as np
from pypdf import PdfReader


def extract_and_clean_pdf(uploaded_file) -> list[dict]:
  """Extracts text page-by-page from a PDF file object and cleans formatting noise."""
  reader = PdfReader(uploaded_file)
  cleaned_pages = []

  for page_idx, page in enumerate(reader.pages, start=1):
    raw_text = page.extract_text() or ""
    text = raw_text.replace("\ufffd", "")
    text = re.sub(r"\.{4,}", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if text:
      cleaned_pages.append({"page": page_idx, "text": text})

  return cleaned_pages


def split_text_with_overlap(
    text: str, chunk_size: int = 1200, overlap: int = 200
) -> list[str]:
  """Splits text on sentence boundaries with a sliding character overlap."""
  sentences = re.split(r"(?<=\.)\s+", text)
  chunks = []
  current_chunk = ""

  for sentence in sentences:
    if len(current_chunk) + len(sentence) + 1 <= chunk_size:
      current_chunk = f"{current_chunk} {sentence}".strip()
    else:
      if current_chunk:
        chunks.append(current_chunk)
        overlap_prefix = current_chunk[-overlap:] if overlap > 0 else ""
        current_chunk = f"{overlap_prefix} {sentence}".strip()
      else:
        for start in range(0, len(sentence), chunk_size - overlap):
          chunks.append(sentence[start : start + chunk_size])
        current_chunk = ""

  if current_chunk:
    chunks.append(current_chunk)

  return chunks


def build_knowledge_base(
    uploaded_file,
    api_key: str,
    chunk_size: int = 1200,
    overlap: int = 200,
    progress_callback=None,
) -> tuple[faiss.IndexFlatIP, list[dict]]:
  """Silently cleans PDF, chunks text, embeds in paced batches, and builds FAISS index."""
  client = genai.Client(api_key=api_key)
  cleaned_pages = extract_and_clean_pdf(uploaded_file)

  all_chunks = []
  for p in cleaned_pages:
    page_chunks = split_text_with_overlap(
        p["text"], chunk_size=chunk_size, overlap=overlap
    )
    for idx, c_text in enumerate(page_chunks, start=1):
      all_chunks.append({
          "chunk_id": f"p{p['page']}_c{idx}",
          "page": p["page"],
          "text": c_text,
      })

  if not all_chunks:
    raise ValueError(
        "No readable text found in this PDF (it may be a scanned image)."
    )

  chunk_texts = [c["text"] for c in all_chunks]
  all_vectors = []
  batch_size = 40
  total_batches = (len(chunk_texts) + batch_size - 1) // batch_size

  for b_idx, i in enumerate(range(0, len(chunk_texts), batch_size), start=1):
    batch = chunk_texts[i : i + batch_size]
    if progress_callback:
      progress_callback(b_idx / total_batches)

    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=batch,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT", output_dimensionality=768
        ),
    )
    all_vectors.extend([emb.values for emb in response.embeddings])

    if i + batch_size < len(chunk_texts):
      time.sleep(25)

  embeddings = np.array(all_vectors).astype("float32")
  faiss.normalize_L2(embeddings)

  index = faiss.IndexFlatIP(embeddings.shape[1])
  index.add(embeddings)

  return index, all_chunks


def analyze_and_rewrite_query(
    question: str,
    chat_history: list[dict],
    sample_doc_text: str,
    api_key: str,
) -> tuple[str, str]:
  """Combines pronoun resolution + intent routing into ONE single LLM call to save API quota."""
  recent_turns = (chat_history or [])[-4:]
  history_text = (
      "\n".join(
          f"{msg['role'].upper()}: {msg['content']}" for msg in recent_turns
      )
      or "None"
  )

  prompt = (
      "Analyze the user's latest message using the conversation history and"
      " document sample.\n1. Rewrite the latest message into a standalone"
      " search query (resolving 'it', 'this', 'that'). If already standalone,"
      " keep it as-is.\n2. Decide routing mode: STRICT (if document is"
      " RBI/SBI/SEBI/legal/policy OR user asks for exact clauses/numbers) or"
      " TUTOR (if educational/technical AND user wants simple explanation or"
      " examples).\n\nOutput EXACTLY two lines in this format:\nQUERY: <rewritten"
      " query>\nMODE: <STRICT or TUTOR>\n\nDocument Sample:"
      f" {sample_doc_text[:600]}\nConversation History:\n{history_text}\nLatest"
      f" Message: {question}"
  )

  client = genai.Client(api_key=api_key)
  resp = client.models.generate_content(
      model="gemini-3.5-flash-lite",
      contents=prompt,
      config=types.GenerateContentConfig(temperature=0.0),
  )

  rewritten_query = question
  mode = "TUTOR"
  for line in resp.text.strip().splitlines():
    if line.startswith("QUERY:"):
      rewritten_query = line.replace("QUERY:", "", 1).strip() or question
    elif line.startswith("MODE:"):
      mode = "STRICT" if "STRICT" in line.upper() else "TUTOR"

  return rewritten_query, mode


def retrieve_top_chunks(
    query: str,
    index: faiss.IndexFlatIP,
    all_chunks: list[dict],
    api_key: str,
    top_k: int = 3,
) -> list[dict]:
  """Embeds the user query and returns the top_k most semantically similar chunks from FAISS."""
  client = genai.Client(api_key=api_key)
  q_response = client.models.embed_content(
      model="gemini-embedding-001",
      contents=query,
      config=types.EmbedContentConfig(
          task_type="RETRIEVAL_QUERY", output_dimensionality=768
      ),
  )
  q_vector = np.array([q_response.embeddings[0].values]).astype("float32")
  faiss.normalize_L2(q_vector)

  k = min(top_k, len(all_chunks))
  scores, indices = index.search(q_vector, k)

  results = []
  for score, idx in zip(scores[0], indices[0]):
    chunk = all_chunks[idx]
    results.append({
        "score": round(float(score), 4),
        "page": chunk["page"],
        "chunk_id": chunk["chunk_id"],
        "text": chunk["text"],
    })
  return results


def generate_grounded_answer(
    question: str,
    index: faiss.IndexFlatIP,
    all_chunks: list[dict],
    api_key: str,
    chat_history: list[dict] | None = None,
    top_k: int = 3,
) -> tuple[str, list[dict]]:
  """Quota-efficient RAG: 1 routing/rewrite call + 1 embedding call + 1 grounded generation call."""
  standalone_query, intent_mode = analyze_and_rewrite_query(
      question, chat_history or [], all_chunks[0]["text"], api_key
  )
  matches = retrieve_top_chunks(
      standalone_query, index, all_chunks, api_key, top_k=top_k
  )

  context_blocks = [
      f"[Source {i} | Page {m['page']}]\n{m['text']}"
      for i, m in enumerate(matches, start=1)
  ]
  context_text = "\n\n".join(context_blocks)
  client = genai.Client(api_key=api_key)

  if intent_mode == "STRICT":
    system_instruction = (
        "You are DocuQuery-AI. Answer the user's question accurately using ONLY"
        " the provided document excerpts. Do not add external assumptions."
        " Cite exact page numbers inline like (Page 14). If the answer is not"
        " in the excerpts, state: 'I could not find this information in the"
        " provided document.'"
    )
    temperature = 0.1
  else:
    system_instruction = (
        "You are DocuQuery-AI. First, explain the concept clearly in plain,"
        " beginner-friendly language using the provided PDF excerpts and cite"
        " exact page numbers inline like (Page 14). Then add a brief section"
        " titled 'Practical Context & Analogies' using your broader knowledge"
        " to make the concept intuitive without contradicting the document."
    )
    temperature = 0.4

  user_prompt = (
      f"Document Excerpts:\n{context_text}\n\n"
      f"User Question: {question}\n"
      f"(Resolved Intent: {standalone_query})"
  )

  response = client.models.generate_content(
      model="gemini-3.5-flash-lite",
      contents=user_prompt,
      config=types.GenerateContentConfig(
          system_instruction=system_instruction,
          temperature=temperature,
      ),
  )

  return response.text, matches