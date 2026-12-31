# BookMind AI — Streamlit RAG dashboard

## Files
- `app.py`: Streamlit UI, animated book logo, chat and live workflow panel.
- `rag.py`: RAG graph, PDF indexing, web fallback, checkpointing and streaming helpers.
- `requirements.txt`: dependencies.

## Keep your existing config.py
The app expects your existing `config.py` to define:
```python
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
EMBED_MODEL = "models/embedding-001"
LLM_MODEL = "gemini-2.0-flash"
CHROMA_DIR = "./chroma_db"
TOP_K = 4
WEB_RESULTS = 5
```
Use the model names and values supported by your Google AI / LangChain account.
Also configure the credentials required by your existing integrations:
- `GOOGLE_API_KEY`
- `TAVILY_API_KEY`

Set the PDF path by adding `PDF_PATH = "your_file.pdf"` to config.py,
or set the `PDF_PATH` environment variable.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Memory behavior
- One `thread_id` is created per Streamlit conversation and reused for every question.
- `InMemorySaver` checkpoints graph state while the process is running.
- `chat_history` is appended with a reducer and used to contextualize follow-up questions.
- Restarting the Streamlit process clears InMemorySaver. For durable memory across restarts,
  replace it with a SQLite or Postgres checkpointer.

## Live graph
The UI consumes `graph.stream(..., stream_mode="updates")`. A node is marked complete only
when LangGraph emits its update. Branches that did not execute remain dim. Web search
continues only after the user approves the LangGraph interrupt.
