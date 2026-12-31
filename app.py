import os
import html
import streamlit as st

from langgraph.types import Command
from rag import (
    build_graph,
    make_thread_config,
    stream_start,
    stream_resume,
)

# ---------------- Page setup ----------------
st.set_page_config(
    page_title="BookMind AI",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Cairo:wght@400;600;700;800&display=swap');

    :root {
      --bg: #100b1b;
      --panel: #1b122b;
      --panel-2: #241735;
      --muted: #aa9bbd;
      --text: #f8f1ff;
      --pink: #ff79c6;
      --purple: #a78bfa;
      --lavender: #d8b4fe;
      --green: #5eead4;
      --line: rgba(216,180,254,.18);
    }
    html, body, [class*="css"] { font-family: Inter, Cairo, sans-serif; }
    .stApp {
      background:
        radial-gradient(circle at 12% 8%, rgba(167,139,250,.16), transparent 28%),
        radial-gradient(circle at 85% 20%, rgba(255,121,198,.12), transparent 26%),
        var(--bg);
      color: var(--text);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container { max-width: 1500px; padding-top: 1.25rem; padding-bottom: 2rem; }
    h1,h2,h3,p,li,label { color: var(--text); }
    .brand {
      display:flex; align-items:center; gap:15px; padding: 8px 0 18px;
    }
    .brand-name {
      font-size: 27px; font-weight: 800; letter-spacing: -.8px;
      background: linear-gradient(90deg,#f5d0fe,#ff79c6,#a78bfa);
      -webkit-background-clip:text; background-clip:text; color:transparent;
    }
    .brand-sub { color:var(--muted); font-size:12px; margin-top:2px; letter-spacing:.8px; }
    .book-logo { width:66px; height:58px; overflow:visible; filter:drop-shadow(0 0 13px rgba(255,121,198,.45)); }
    .book-left { transform-origin: 50% 75%; animation: pageLeft 3.2s ease-in-out infinite; }
    .book-right { transform-origin: 50% 75%; animation: pageRight 3.2s ease-in-out infinite; }
    .spark { animation: twinkle 1.7s ease-in-out infinite alternate; transform-origin:center; }
    .spark.s2 { animation-delay:.55s; }
    .spark.s3 { animation-delay:1s; }
    @keyframes pageLeft { 0%,100%{transform:rotate(0deg)} 50%{transform:rotate(-5deg)} }
    @keyframes pageRight { 0%,100%{transform:rotate(0deg)} 50%{transform:rotate(5deg)} }
    @keyframes twinkle { from{opacity:.35;transform:scale(.7)} to{opacity:1;transform:scale(1.2)} }
    .top-chip {
      display:inline-flex; align-items:center; gap:7px; border:1px solid var(--line);
      background:rgba(36,23,53,.75); color:#e9d5ff; padding:7px 12px;
      border-radius:999px; font-size:12px;
    }
    .panel {
      background:linear-gradient(145deg,rgba(35,22,52,.94),rgba(24,15,37,.94));
      border:1px solid var(--line); border-radius:20px; padding:18px;
      box-shadow:0 14px 40px rgba(0,0,0,.18);
    }
    .panel-title { font-size:14px; font-weight:800; letter-spacing:.3px; margin-bottom:4px; }
    .panel-caption { color:var(--muted); font-size:11px; margin-bottom:16px; }
    .metric {
      background:rgba(255,255,255,.035); border:1px solid var(--line);
      border-radius:13px; padding:10px 12px;
    }
    .metric-label { color:var(--muted); font-size:10px; text-transform:uppercase; letter-spacing:1px; }
    .metric-value { color:#fce7f3; font-weight:800; font-size:17px; margin-top:3px; }
    .graph-node {
      border:1px solid rgba(216,180,254,.15); border-radius:12px;
      padding:10px 12px; margin:5px 0; background:rgba(255,255,255,.025);
      color:#988aa9; display:flex; align-items:center; gap:9px;
      transition:all .25s ease; font-size:12px;
    }
    .graph-node .dot { width:8px; height:8px; border-radius:50%; background:#655775; flex:none; }
    .graph-node.active {
      color:#fff; border-color:#ff79c6; background:rgba(255,121,198,.13);
      box-shadow:0 0 9px rgba(255,121,198,.35), 0 0 22px rgba(167,139,250,.18);
    }
    .graph-node.active .dot { background:#ff79c6; box-shadow:0 0 10px #ff79c6; animation:pulse 1s infinite; }
    .graph-node.done {
      color:#e9d5ff; border-color:rgba(94,234,212,.45); background:rgba(94,234,212,.07);
    }
    .graph-node.done .dot { background:#5eead4; box-shadow:0 0 8px rgba(94,234,212,.7); }
    .graph-node.skipped { opacity:.35; }
    .graph-arrow { color:#725d88; text-align:center; font-size:15px; line-height:13px; }
    .branch-label { color:#b9a6cc; font-size:10px; text-align:center; margin:4px 0; }
    @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }
    .chat-bubble-user {
      margin:10px 0 10px auto; max-width:88%; padding:13px 16px;
      border-radius:17px 17px 4px 17px; background:linear-gradient(120deg,#7c3aed,#c026d3);
      color:white; font-size:14px;
    }
    .chat-bubble-assistant {
      margin:10px auto 14px 0; max-width:96%; padding:15px 17px;
      border-radius:17px 17px 17px 4px; background:rgba(255,255,255,.055);
      border:1px solid var(--line); color:#f8f1ff; font-size:14px;
    }
    .answer-meta { color:#c4b5fd; font-size:11px; margin-bottom:7px; }
    .source-pill {
      display:inline-block; margin:4px 5px 0 0; padding:4px 9px;
      border-radius:999px; background:rgba(167,139,250,.12);
      border:1px solid rgba(167,139,250,.25); color:#e9d5ff; font-size:10px;
    }
    .empty-state { text-align:center; padding:36px 12px; color:#b9a6cc; }
    .empty-icon { font-size:44px; margin-bottom:8px; }
    .stTextInput input, .stChatInput textarea {
      background:#21152f !important; color:#fff !important;
      border:1px solid rgba(216,180,254,.3) !important; border-radius:14px !important;
    }
    .stButton button {
      border-radius:12px; border:1px solid rgba(255,121,198,.45);
      background:linear-gradient(110deg,#9333ea,#db2777); color:white;
      font-weight:700; min-height:42px;
    }
    .stButton button:hover { border-color:#fbcfe8; box-shadow:0 0 15px rgba(255,121,198,.25); }
    [data-testid="stChatInput"] { border-color:rgba(216,180,254,.35) !important; }
    .status-note { color:#b9a6cc; font-size:11px; padding-top:7px; }
    @media (max-width: 900px) {
      .brand-name {font-size:22px}
      .panel {padding:13px}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------- Animated book logo ----------------
logo_html = """
<div class="brand">
  <svg class="book-logo" viewBox="0 0 100 82" role="img" aria-label="BookMind AI open book logo">
    <defs>
      <linearGradient id="cover" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0" stop-color="#f0abfc"/><stop offset="1" stop-color="#c026d3"/>
      </linearGradient>
      <linearGradient id="page" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0" stop-color="#fff7ff"/><stop offset="1" stop-color="#d8b4fe"/>
      </linearGradient>
    </defs>
    <path d="M10 20 Q30 12 49 27 L49 70 Q29 56 10 64 Z" fill="url(#cover)" opacity=".95"/>
    <path d="M90 20 Q70 12 51 27 L51 70 Q71 56 90 64 Z" fill="#a78bfa" opacity=".95"/>
    <path class="book-left" d="M13 18 Q31 13 48 27 L48 65 Q29 52 13 59 Z" fill="url(#page)" stroke="#fff" stroke-width="1.2"/>
    <path class="book-right" d="M87 18 Q69 13 52 27 L52 65 Q71 52 87 59 Z" fill="#fce7f3" stroke="#fff" stroke-width="1.2"/>
    <path d="M50 27 L50 70" stroke="#7e22ce" stroke-width="2"/>
    <path d="M21 30 Q33 27 42 34 M21 39 Q33 36 42 43 M58 34 Q69 27 79 30 M58 43 Q69 36 79 39" stroke="#c084fc" stroke-width="2" fill="none" stroke-linecap="round"/>
    <path class="spark" d="M50 5 L53 13 L61 16 L53 19 L50 27 L47 19 L39 16 L47 13 Z" fill="#f9a8d4"/>
    <circle class="spark s2" cx="12" cy="12" r="3" fill="#f0abfc"/>
    <circle class="spark s3" cx="88" cy="8" r="2.5" fill="#f9a8d4"/>
  </svg>
  <div>
    <div class="brand-name">BookMind AI</div>
    <div class="brand-sub">READ • RETRIEVE • UNDERSTAND</div>
  </div>
</div>
"""
st.markdown(logo_html, unsafe_allow_html=True)

# ---------------- Session state ----------------
defaults = {
    "thread_cfg": make_thread_config(),
    "messages": [],
    "graph": None,
    "graph_error": None,
    "pending": None,
    "node_status": {},
    "last_origin": None,
    "last_sources": [],
    "pdf_path": "",
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

NODE_LABELS = {
    "contextualize": "Understand conversation",
    "retrieve": "Retrieve PDF chunks",
    "grade": "Grade PDF relevance",
    "generate_pdf": "Generate PDF answer",
    "ask_user": "Request web approval",
    "web_search": "Search the web",
    "generate_web": "Generate web answer",
    "refuse": "Return not found",
    "save_assistant_turn": "Save conversation turn",
}
PDF_PATH = os.getenv("PDF_PATH", getattr(__import__("config"), "PDF_PATH", "document.pdf"))


def reset_graph_view():
    st.session_state.node_status = {}


def render_graph(statuses, origin=None):
    """Render a real-time visual state of the LangGraph execution path."""
    def node(node_id, label):
        state = statuses.get(node_id, "idle")
        css = "graph-node"
        if state == "active":
            css += " active"
        elif state == "done":
            css += " done"
        elif state == "skipped":
            css += " skipped"
        icon = "✓" if state == "done" else ("✦" if state == "active" else "")
        return (
            f'<div class="{css}"><span class="dot"></span>'
            f'<span style="flex:1">{html.escape(label)}</span>'
            f'<b style="color:#f9a8d4">{icon}</b></div>'
        )

    def arrow():
        return '<div class="graph-arrow">↓</div>'

    parts = [
        '<div class="panel">',
        '<div class="panel-title">LIVE WORKFLOW</div>',
        '<div class="panel-caption">The highlighted path follows the nodes actually executed.</div>',
        node("contextualize", "Understand conversation"),
        arrow(),
        node("retrieve", "Retrieve from PDF"),
        arrow(),
        node("grade", "Grade relevance"),
        '<div class="branch-label">DECISION · PDF answerable?</div>',
        '<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px">',
        '<div><div class="branch-label">YES · PDF</div>',
        node("generate_pdf", "Generate PDF answer"),
        '</div><div><div class="branch-label">NO · WEB FLOW</div>',
        node("ask_user", "Ask permission"),
        arrow(),
        node("web_search", "Tavily web search"),
        arrow(),
        node("generate_web", "Generate web answer"),
        node("refuse", "Declined / not found"),
        '</div></div>',
        arrow(),
        node("save_assistant_turn", "Save conversation turn"),
        '</div>',
    ]
    st.markdown("".join(parts), unsafe_allow_html=True)


def update_graph_from_event(event):
    """Mark the node returned by LangGraph as completed."""
    for node_name in event.keys():
        if node_name == "__interrupt__":
            continue
        st.session_state.node_status[node_name] = "done"
        # A branch that did not execute stays dim. We don't mark it complete.
    return next((name for name in event.keys() if name != "__interrupt__"), None)


def execute_stream(stream):
    """Consume LangGraph update events and refresh the graph panel."""
    interrupted = None
    for event in stream:
        if "__interrupt__" in event:
            interrupted = event["__interrupt__"]
            break
        update_graph_from_event(event)
        graph_slot = st.session_state.get("_graph_slot")
        if graph_slot is not None:
            with graph_slot:
                render_graph(st.session_state.node_status)
    return interrupted


def finish_from_result(result):
    answer = result.get("answer", "No answer was returned.")
    origin = result.get("origin", "none")
    sources = result.get("sources", [])
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "origin": origin,
        "sources": sources,
    })
    st.session_state.last_origin = origin
    st.session_state.last_sources = sources
    st.session_state.pending = None

    # Dim branches that were not taken; only the executed route stays lit.
    if origin == "PDF":
        for node_id in ("ask_user", "web_search", "generate_web", "refuse"):
            if st.session_state.node_status.get(node_id) != "done":
                st.session_state.node_status[node_id] = "skipped"
    elif origin == "web":
        st.session_state.node_status["ask_user"] = "done"
        st.session_state.node_status["web_search"] = "done"
        st.session_state.node_status["generate_web"] = "done"
        for node_id in ("generate_pdf", "refuse"):
            if st.session_state.node_status.get(node_id) != "done":
                st.session_state.node_status[node_id] = "skipped"
    else:
        for node_id in ("generate_pdf", "web_search", "generate_web"):
            if st.session_state.node_status.get(node_id) != "done":
                st.session_state.node_status[node_id] = "skipped"


def run_new_question(question):
    st.session_state.messages.append({"role": "user", "content": question})
    reset_graph_view()
    st.session_state.node_status["contextualize"] = "active"
    with st.spinner("BookMind is reading and tracing the workflow..."):
        events = stream_start(
            st.session_state.graph,
            question,
            st.session_state.thread_cfg,
        )
        interrupted = execute_stream(events)

    if interrupted is not None:
        st.session_state.pending = {"question": question}
        st.session_state.node_status["ask_user"] = "active"
    else:
        state = st.session_state.graph.get_state(st.session_state.thread_cfg).values
        finish_from_result(state)


def resume_pending(approved):
    if not st.session_state.pending:
        return
    with st.spinner("Continuing the workflow..."):
        events = stream_resume(
            st.session_state.graph,
            st.session_state.thread_cfg,
            approved,
        )
        execute_stream(events)
    state = st.session_state.graph.get_state(st.session_state.thread_cfg).values
    finish_from_result(state)



# ---------------- Lazy graph initialization ----------------
# Build once per Streamlit session. The same graph/checkpointer and thread id
# are reused across all questions in this browser session.
if st.session_state.graph is None and st.session_state.graph_error is None:
    try:
        if not os.path.isfile(PDF_PATH):
            raise FileNotFoundError(
                f"PDF not found: {PDF_PATH}. Set PDF_PATH in config.py."
            )
        with st.spinner("Preparing your PDF knowledge base..."):
            st.session_state.graph = build_graph(PDF_PATH)
    except Exception as exc:
        st.session_state.graph_error = str(exc)

if st.session_state.graph_error:
    st.error(f"Could not initialize BookMind: {st.session_state.graph_error}")
    st.info("Check config.py, the PDF path, API keys, and installed dependencies.")

# ---------------- Layout ----------------
left, right = st.columns([1.72, 1], gap="large")

with left:
    st.markdown(
        '<div class="top-chip">✧ Your document-aware AI reading companion</div>',
        unsafe_allow_html=True,
    )
    st.markdown("## Ask your PDF anything")
    st.markdown(
        '<p style="color:#aa9bbd;margin-top:-12px">Ask a question and watch the retrieval workflow take the path it needs.</p>',
        unsafe_allow_html=True,
    )

    # PDF status / configuration
    with st.expander("📚 Knowledge source", expanded=False):
        st.caption(f"PDF path: `{PDF_PATH}`")
        if os.path.isfile(PDF_PATH):
            st.success("PDF file found.")
        else:
            st.warning("PDF file not found. Set PDF_PATH in config.py or the environment.")
        st.caption("This version uses the PDF configured in your existing config.py.")

    # Chat history
    chat_area = st.container()
    with chat_area:
        if not st.session_state.messages:
            st.markdown(
                """
                <div class="panel empty-state">
                  <div class="empty-icon">📖✨</div>
                  <div style="font-size:18px;font-weight:800;color:#f5d0fe">A little knowledge, a lot of intelligence.</div>
                  <div style="font-size:12px;margin-top:8px">Ask about your PDF to start the live workflow.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            for message in st.session_state.messages:
                safe_content = html.escape(str(message.get("content", ""))).replace("\n", "<br>")
                if message["role"] == "user":
                    st.markdown(
                        f'<div class="chat-bubble-user">{safe_content}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    origin = message.get("origin", "none")
                    label = "PDF SOURCE" if origin == "PDF" else ("WEB SOURCE" if origin == "web" else "NO SOURCE")
                    sources = message.get("sources", [])
                    source_html = "".join(
                        f'<span class="source-pill">{html.escape(str(src))}</span>'
                        for src in sources
                    )
                    st.markdown(
                        f'<div class="chat-bubble-assistant">'
                        f'<div class="answer-meta">✦ {label}</div>'
                        f'{safe_content}<div style="margin-top:9px">{source_html}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

    # Human approval appears only when the graph really reaches interrupt().
    if st.session_state.pending:
        st.markdown(
            '<div class="panel"><b>🔎 The PDF did not provide a complete answer.</b>'
            '<div class="status-note">Would you like BookMind to search the web?</div></div>',
            unsafe_allow_html=True,
        )
        yes_col, no_col = st.columns(2)
        with yes_col:
            if st.button("✓ Yes, search the web", use_container_width=True):
                st.session_state.node_status["web_search"] = "active"
                resume_pending(True)
                st.rerun()
        with no_col:
            if st.button("✕ No, stay in the PDF", use_container_width=True):
                st.session_state.node_status["refuse"] = "active"
                resume_pending(False)
                st.rerun()

    prompt = st.chat_input(
        "Ask a question about your PDF...",
        disabled=st.session_state.graph is None or st.session_state.pending is not None,
    )
    if prompt:
        run_new_question(prompt)
        st.rerun()

with right:
    st.session_state["_graph_slot"] = st.empty()
    with st.session_state["_graph_slot"].container():
        render_graph(st.session_state.node_status)

    st.markdown(
        """
        <div class="panel" style="margin-top:14px">
          <div class="panel-title">SESSION STATUS</div>
          <div class="panel-caption">Current conversation and answer source</div>
        """,
        unsafe_allow_html=True,
    )
    m1, m2 = st.columns(2)
    with m1:
        st.markdown(
            f'<div class="metric"><div class="metric-label">Turns</div>'
            f'<div class="metric-value">{sum(1 for x in st.session_state.messages if x["role"]=="user")}</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        origin = st.session_state.last_origin or "—"
        st.markdown(
            f'<div class="metric"><div class="metric-label">Last source</div>'
            f'<div class="metric-value">{html.escape(origin)}</div></div>',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

    if st.button("↻ New conversation", use_container_width=True):
        st.session_state.thread_cfg = make_thread_config()
        st.session_state.messages = []
        st.session_state.pending = None
        st.session_state.last_origin = None
        st.session_state.last_sources = []
        reset_graph_view()
        st.rerun()
