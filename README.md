# Async-SpecGraph-RAG

High-performance Graph-RAG with asynchronous speculative decoding.

## Setup

```bash
pip install -r requirements.txt
export GOOGLE_API_KEY=your_key
# or: export GEMINI_API_KEY=your_key
```

Place your knowledge graph at `data/knowledge_graph.json` (see `data/knowledge_graph.schema.json`).

## Run

```bash
# Async speculative Graph-RAG
python main.py --mode async-spec --query "Who works at Acme Corp?"

# Sequential baseline
python main.py --mode sequential --query "Who works at Acme Corp?"

# Compare both and compute speedup
python main.py --mode compare --query "Who works at Acme Corp?"

# Live experiment dashboard (SSE)
python run_web.py
# open http://localhost:5000
```
