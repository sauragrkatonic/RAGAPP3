import streamlit as st
from pathlib import Path
from functions2 import ingest_pdf, search, build_and_ask4, answer_with_images2

# --- Setup ---
st.set_page_config(page_title="📚 Multimodal RAG Chatbot", layout="wide")
st.title("🤖 Multimodal RAG Chatbot (PDFs + Images + Gemini)")

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# --- Session State for Chat History ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "doc_ids" not in st.session_state:
    st.session_state.doc_ids = []

# for msg in st.session_state.chat_history:
#     if msg["role"] == "user":
#         with st.chat_message("user"):
#             st.write(msg["content"])
#     elif msg["role"] == "assistant":
#         with st.chat_message("assistant"):
#             st.write(msg["content"])
#             if "images" in msg and msg["images"]:
#                 for img in msg["images"]:
#                     st.image(img, use_column_width=True)


# --- Upload PDFs ---
uploaded_pdfs = st.file_uploader(
    "Upload one or more PDFs", type=["pdf"], accept_multiple_files=True
)

if uploaded_pdfs:
    for uploaded_pdf in uploaded_pdfs:
        pdf_path = UPLOAD_DIR / uploaded_pdf.name
        with open(pdf_path, "wb") as f:
            f.write(uploaded_pdf.getbuffer())
        doc_id = Path(uploaded_pdf.name).stem
        if doc_id not in st.session_state.doc_ids:
            st.session_state.doc_ids.append(doc_id)
            st.info(f"Ingesting {uploaded_pdf.name}...")
            ingest_pdf(str(pdf_path), doc_id)
    st.success(f"✅ {len(uploaded_pdfs)} PDFs ingested into Pinecone!")

# --- Chat UI ---
st.subheader("💬 Chat with your PDFs")

user_query = st.chat_input("Ask a question...")

if user_query:
    # --- Search + RAG ---
    matches = search(user_query, top_k=12, filters={"doc_id": {"$in": st.session_state.doc_ids}})
    answer, images = build_and_ask4(matches, user_query)

    # --- Save to history ---
    st.session_state.chat_history.append({
        "role": "user",
        "content": user_query
    })
    st.session_state.chat_history.append({
        "role": "assistant",
        "content": answer,
        "images": [
        img.metadata["image_path"] for img in images if img.score > 0.75
    ]
    })

# --- Display chat history ---
# for msg in st.session_state.chat_history:
#     if msg["role"] == "user":
#         with st.chat_message("user"):
#             st.write(msg["content"])
#     elif msg["role"] == "assistant":
#         with st.chat_message("assistant"):
#             st.write(msg["content"])
#             if "images" in msg and msg["images"]:
#                 for img in msg["images"]:
#                     st.image(img, use_column_width=True)

for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.write(msg["content"])
    elif msg["role"] == "assistant":
        with st.chat_message("assistant"):
            st.write(msg["content"])
            if "images" in msg and msg["images"]:
                for img_path in msg["images"]:
                    st.image(img_path, use_container_width=True)