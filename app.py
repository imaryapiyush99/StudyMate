import io
import streamlit as st

from ingest import ingest_pdf
from index import VectorStore
from llm import quick_reply, stream_answer

MIN_SIMILARITY = 0.5

MODELS = {
    "Groq · gpt-oss-20b (Fast)": ("groq", "openai/gpt-oss-20b"),
    "Groq · gpt-oss-120b": ("groq", "openai/gpt-oss-120b"),
    "Gemini · gemini-4-hydrogen": ("gemini", "gemini-4-hydrogen"),
    "Gemini · gemini-3.5-flash-lite": ("gemini", "gemini-3.5-flash-lite"),
}


def avatar_svg(letter: str, bg: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        f'<circle cx="16" cy="16" r="16" fill="{bg}"/>'
        f'<text x="16" y="21" text-anchor="middle" fill="#F2E8D3" '
        f'font-size="14" font-weight="600" font-family="sans-serif">{letter}</text></svg>'
    )


def show_citations(sources: list[tuple[int, int]], total_chunks: int) -> None:
    if sources:
        st.markdown(" ".join(f":primary-badge[Source {i} · p. {page}]" for i, page in sources))
        st.caption(f"Generated from {total_chunks} retrieved chunks")


USER_AVATAR = avatar_svg("U", "#1F1812")
BOT_AVATAR = avatar_svg("S", "#2E5240")

st.set_page_config(page_title="StudyMate", page_icon="📚", layout="wide", initial_sidebar_state="expanded")
st.markdown(
    """<style>
    [data-testid="stChatMessage"] { background: transparent; }
    [data-testid="stFileUploaderDropzone"] {
        border: 1.5px dashed #CBB99B;
        background-color: #F2E8D3;
    }
    [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileUploaderDropzoneInstructions"]) {
        flex-direction: column;
        align-items: center;
        text-align: center;
        gap: 0.6rem;
    }
    [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] {
        order: 1;
        align-self: center;
        text-align: center;
    }
    [data-testid="stFileUploaderDropzoneInstructions"] > div::before {
        content: "Drag and drop PDFs here";
        display: block;
        font-size: 0.9rem;
        font-weight: 600;
        color: #1F1812;
        margin-bottom: 2px;
    }
    [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileUploaderDropzoneInstructions"]) > span {
        order: 2;
        width: auto;
    }
    .st-key-step_01, .st-key-step_02, .st-key-step_03, [data-testid="stExpander"] {
        background-color: #EADBC0;
        border-radius: 10px;
    }
    </style>""",
    unsafe_allow_html=True,
)

ss = st.session_state
ss.setdefault("model_provider", "groq")
ss.setdefault("model_name", "openai/gpt-oss-20b")
ss.setdefault("vector_store", None)
ss.setdefault("file_signature", None)
ss.setdefault("messages", [])
ss.setdefault("hits", [])
ss.setdefault("closest", None)
ss.setdefault("chunks", [])
ss.setdefault("k", 4)
ss.setdefault("uploader_key", 0)


with st.sidebar:
    st.title("Study:primary[Mate.]")
    st.caption("Ask your notes. See the source.")
    st.divider()

    st.markdown(":primary[**D O C U M E N T S**]")
    files = st.file_uploader(
        "Upload your PDFs", type="pdf", accept_multiple_files=True,
        key=f"uploader_{ss.uploader_key}",
    )

    if files:
        signature = tuple((f.name, f.size) for f in files)
        if signature != ss.file_signature:
            with st.spinner("Reading and indexing..."):
                chunks = []
                for file in files:
                    try:
                        chunks += ingest_pdf(io.BytesIO(file.getvalue()), file_name=file.name)
                    except ValueError:
                        st.error(f"No text found in {file.name}. Scanned PDFs aren’t supported yet.")

                ss.chunks = chunks
                if ss.chunks:
                    ss.vector_store = VectorStore(chunks=ss.chunks, min_similarity=MIN_SIMILARITY)
                    ss.file_signature = signature
                    ss.messages, ss.hits, ss.closest = [], [], None
                else:
                    ss.vector_store = None
                    ss.file_signature = None

    if ss.vector_store:
        file_count = len(files) if files else len({c["source"] for c in ss.chunks})
        st.success(f"Indexed {file_count} files · {len(ss.chunks)} chunks")
    else:
        with st.container(border=True):
            st.caption("No documents indexed yet")

    st.divider()
    st.markdown(":primary[**S E T T I N G S**]")
    choice = st.selectbox("Model", list(MODELS.keys()), disabled=ss.vector_store is None)
    ss.model_provider, ss.model_name = MODELS[choice]
    ss.k = st.slider("Chunks to retrieve (k)", 1, 8, ss.k, disabled=ss.vector_store is None)

    if ss.vector_store:
        if st.button("Clear documents", use_container_width=True):
            ss.vector_store = None
            ss.file_signature = None
            ss.messages, ss.hits, ss.closest, ss.chunks = [], [], None, []
            ss.uploader_key += 1
            st.rerun()

    provider_label = "Groq" if ss.model_provider == "groq" else "Gemini"
    st.caption(f"bge-small-en-v1.5 · FAISS · {provider_label}")

st.markdown(":primary[S &nbsp;T &nbsp;U &nbsp;D &nbsp;Y &nbsp;&nbsp;  A &nbsp;S &nbsp;S &nbsp;I &nbsp;S &nbsp;T &nbsp;A &nbsp;N &nbsp;T]")
st.title("Ask your notes anything:primary[.]")
st.caption(
    "Answers come only from your uploaded PDFs, with exact passages shown beside them."
    if ss.vector_store
    else "Upload a PDF, ask in your own words, and read the answer next to the passage it came from."
)
question = st.chat_input(
    "Ask a question about your notes…" if ss.vector_store else "Upload a PDF to start asking…",
    disabled=ss.vector_store is None,
)

if ss.vector_store is None:
    steps = [
        ("01", "Upload", "Drop one or more PDFs in the sidebar. Text is read page by page."),
        ("02", "Ask", "Type a question in your own words. It doesn’t need to match the wording in your notes."),
        ("03", "Verify", "Read the answer beside the exact passages and page numbers it came from."),
    ]
    for col, (n, title, text) in zip(st.columns(3), steps):
        with col.container(border=True, key=f"step_{n}"):
            st.caption(f":primary[{n}]")
            st.subheader(title)
            st.caption(text)
    st.info("Start by uploading a PDF in the sidebar. Scanned (image-only) PDFs aren’t supported yet.", icon=":material/arrow_back:")
    st.stop()

reply = quick_reply(question) if question else None
if question:
    if reply is not None:
        ss.hits, ss.closest = [], None
    else:
        ss.hits = ss.vector_store.search_store(query=question, top_k=ss.k)
        ss.closest = ss.vector_store.last_closest

left, right = st.columns([3, 2])

with left:
    for message in ss.messages:
        avatar = USER_AVATAR if message["role"] == "user" else BOT_AVATAR
        with st.chat_message(message["role"], avatar=avatar):
            if message.get("warning"):
                body = f":primary[**{message['content']}**]"
                if message.get("note"):
                    body += f"\n\n{message['note']}"
                st.warning(body)
            else:
                st.write(message["content"])
                show_citations(message.get("sources", []), message.get("total_chunks", 0))

    if question:
        with st.chat_message("user", avatar=USER_AVATAR):
            st.write(question)
        with st.chat_message("assistant", avatar=BOT_AVATAR):
            sources: list[tuple[int, int]] = []
            total_chunks = 0
            note = None
            is_warning = False

            if reply is not None:
                answer = reply
                st.write(answer)
            elif not ss.hits:
                is_warning = True
                answer = "I couldn't find this in your uploaded notes."
                if ss.closest:
                    note = (
                        f"The closest passage scored {ss.closest['score']:.2f}, below the "
                        f"{MIN_SIMILARITY:.2f} relevance cutoff, so no answer was generated. "
                        "Try rephrasing, or upload the document that covers this topic."
                    )
                else:
                    note = f"No passage cleared the {MIN_SIMILARITY:.2f} relevance cutoff, so no answer was generated."
                st.warning(f":primary[**{answer}**]\n\n{note}")
            else:
                try:
                    stream = stream_answer(question, ss.hits, model_provider=ss.model_provider, model_name=ss.model_name)
                    answer = st.write_stream(stream)
                    cited = [(i, h["chunk"]["page"]) for i, h in enumerate(ss.hits, 1) if f"Source {i}" in answer]
                    sources = cited or [(i, h["chunk"]["page"]) for i, h in enumerate(ss.hits, 1)]
                    total_chunks = len(ss.hits)
                    show_citations(sources, total_chunks)
                except Exception as e:
                    answer = None
                    st.error(f"Model error ({ss.model_name}): {e}")

        if answer:
            ss.messages += [
                {"role": "user", "content": question},
                {
                    "role": "assistant",
                    "content": answer,
                    "warning": is_warning,
                    "note": note,
                    "sources": sources,
                    "total_chunks": total_chunks,
                },
            ]

with right:
    h_left, h_right = st.columns([1, 1])
    h_left.markdown(":primary[**S O U R C E S**]")
    if ss.hits:
        h_right.caption(f"top {len(ss.hits)} retrieved")
        for i, h in enumerate(ss.hits, 1):
            chunk = h["chunk"]
            with st.expander(f"Source {i} · page {chunk['page']}  :green-badge[{h['score']:.2f}]", expanded=i <= 2):
                st.caption(chunk["source"])
                st.write(chunk["text"])
    elif ss.closest:
        h_right.caption("none above cutoff")
        chunk = ss.closest["chunk"]
        with st.expander(f"Closest match · page {chunk['page']}  :gray-badge[{ss.closest['score']:.2f}]", expanded=False):
            st.caption(chunk["source"])
            st.write(chunk["text"])
