from rag_engine import build_knowledge_base, generate_grounded_answer
import streamlit as st

st.set_page_config(
    page_title="DocuQuery-AI",
    page_icon="📄",
    layout="wide",
)

st.title("📄 DocuQuery-AI")
st.caption("Upload any PDF and ask questions with verified page citations.")

# --- Session State Initialization ---
if "faiss_index" not in st.session_state:
  st.session_state.faiss_index = None
if "chunks" not in st.session_state:
  st.session_state.chunks = None
if "active_file_id" not in st.session_state:
  st.session_state.active_file_id = None
if "doc_name" not in st.session_state:
  st.session_state.doc_name = None
if "messages" not in st.session_state:
  st.session_state.messages = []

# --- Sidebar: Minimalist Consumer Controls ---
with st.sidebar:
  api_key = st.text_input(
      "Gemini API Key",
      type="password",
      placeholder="AIza...",
  )

  uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

  # Automatically process the PDF the moment it is uploaded (no button needed)
  if uploaded_file and api_key:
    if st.session_state.active_file_id != uploaded_file.file_id:
      progress_bar = st.progress(0)
      with st.spinner(f"Reading '{uploaded_file.name}'..."):
        try:
          index, chunks = build_knowledge_base(
              uploaded_file=uploaded_file,
              api_key=api_key,
              chunk_size=1200,
              overlap=200,
              progress_callback=lambda p: progress_bar.progress(p),
          )
          st.session_state.faiss_index = index
          st.session_state.chunks = chunks
          st.session_state.active_file_id = uploaded_file.file_id
          st.session_state.doc_name = uploaded_file.name
          st.session_state.messages = []
          progress_bar.empty()
          st.success(f"Ready: {uploaded_file.name}")
        except Exception as e:
          progress_bar.empty()
          st.error(f"Could not read PDF: {e}")

  if st.session_state.doc_name:
    st.divider()
    st.markdown(f"**Document:** {st.session_state.doc_name}")
    if st.button("New Chat", use_container_width=True):
      st.session_state.messages = []
      st.rerun()

# --- Main Chat Interface ---
if not api_key:
  st.info("Enter your Gemini API Key in the sidebar to begin.")
elif st.session_state.faiss_index is None:
  st.info("Upload a PDF in the sidebar to start chatting.")
else:
  for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
      st.markdown(msg["content"])
      if msg.get("sources"):
        with st.expander("Sources"):
          for idx, src in enumerate(msg["sources"], start=1):
            st.markdown(f"**Page {src['page']}**")
            st.caption(src["text"])

  if user_query := st.chat_input(f"Ask anything about {st.session_state.doc_name}..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
      st.markdown(user_query)

    with st.chat_message("assistant"):
      with st.spinner("Thinking..."):
        try:
          answer, sources = generate_grounded_answer(
              question=user_query,
              index=st.session_state.faiss_index,
              all_chunks=st.session_state.chunks,
              api_key=api_key,
              chat_history=st.session_state.messages[:-1],
              top_k=3,
          )
          st.markdown(answer)
          with st.expander("Sources"):
            for idx, src in enumerate(sources, start=1):
              st.markdown(f"**Page {src['page']}**")
              st.caption(src["text"])

          st.session_state.messages.append({
              "role": "assistant",
              "content": answer,
              "sources": sources,
          })
        except Exception as e:
          st.error(f"Something went wrong: {e}")