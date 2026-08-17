# IIT Delhi Central Library — Hybrid Neural IR Chatbot

A multi-stage hybrid information retrieval system and AI-powered chatbot for IIT Delhi's Central Library catalog (156K+ records).

## Architecture

```
User Query
    │
    ▼
┌──────────────────────┐
│  Intent Classifier    │  15-class regex classifier
│  (15 intents)         │
└──────────┬───────────┘
           │
    ┌──────┴──────┐
    ▼             ▼
┌────────┐  ┌──────────┐
│ Search │  │Recommend │
└───┬────┘  └────┬─────┘
    │            │
    ▼            ▼
┌─────────────────────────────────────────┐
│         HYBRID RETRIEVAL PIPELINE       │
│                                         │
│  Stage 1a: Okapi BM25 (sparse)         │
│  Stage 1b: all-MiniLM-L6-v2 (dense)    │
│  Fusion:   Reciprocal Rank Fusion (RRF) │
│  Stage 2:  Cross-Encoder Re-ranking     │
│  + Query Expansion (embedding-based)    │
└─────────────────────────────────────────┘
    │
    ▼
┌──────────────────────┐
│  Persona Recommender │  Netflix-style session-based
│  (UserProfile)       │  recency-weighted embeddings
└──────────────────────┘
```

## Features

### Hybrid Neural IR Pipeline
- **Okapi BM25** (k1=1.5, b=0.75) with field-weighted boosting (title 2×, author 1.5×)
- **Dense Retrieval** using `all-MiniLM-L6-v2` (384-dim sentence embeddings, 156K pre-computed)
- **Reciprocal Rank Fusion** (k=60) merging sparse + dense ranked lists
- **Cross-Encoder Re-ranking** using `ms-marco-MiniLM-L-6-v2` for Stage-2 precision
- **Embedding-Based Query Expansion** (top-5000 vocab, cosine ≥ 0.3)

### Persona-Based Recommendation (Netflix-style)
- Session-based user profiling with exponential recency decay (half-life=5)
- Aggregated interest vector from user's query embedding history
- 70/30 interest-category blending for targeted discovery
- Seen-item deduplication across the session

### NLP & Search Features
- Levenshtein fuzzy matching (edit distance ≤ 1) with inverted index
- Spell correction (frequency-weighted suggestions)
- TF-IDF cosine similarity for book-to-book recommendations
- Faceted filtering (type, publisher, place)
- Paginated terminal output with colored formatting

### LangGraph Agent (`agent.py`)
- 10-node state-machine DAG with conditional routing
- Typed state management (`ChatState` TypedDict)
- Mermaid graph visualization

## Ablation Study Results

| Strategy | P@5 | NDCG@10 | MRR |
|----------|-----|---------|-----|
| BM25 Only | 0.933 | 0.972 | 0.967 |
| Dense Embeddings Only | 0.907 | 0.958 | 0.933 |
| Hybrid (BM25+Dense+RRF) | 0.933 | 0.968 | 0.933 |
| Hybrid + Query Expansion | 0.773 | 0.892 | 0.847 |
| **Full Pipeline** | **0.987** | **0.995** | **1.000** |

## Setup

```bash
# Clone
git clone https://github.com/<your-username>/iitd-library-chatbot.git
cd iitd-library-chatbot

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### Data
Place `koha_books_export.csv` (IIT Delhi Koha catalog export) in the project root.
The embeddings cache (`embeddings_cache.npy`) is auto-generated on first run.

## Usage

```bash
# Run the rule-based chatbot
python library_chatbot.py

# Run the LangGraph agent
python agent.py

# Run the ablation study
python ablation_study.py

# Run tests
python -m pytest test_chatbot.py test_agent.py test_semantic.py -v
```

### Example Commands
```
▶ machine learning                    # Search by keywords
▶ books by Cormen                     # Search by author
▶ recommend on neural networks        # Semantic recommendation
▶ recommend for me                    # Persona-based (Netflix-style)
▶ my profile                          # View interest profile
▶ similar to Introduction to Algorithms
▶ filter journals                     # Faceted filtering
▶ evaluate                            # Run IR benchmark
▶ more                                # Next page
```

## Project Structure

```
├── library_chatbot.py     # Core: search index, BM25, hybrid retriever,
│                          #   persona recommender, cross-encoder, intent
│                          #   classifier, REPL chatbot (2048 lines)
├── agent.py               # LangGraph state-machine agent (650 lines)
├── ablation_study.py      # 5-strategy IR benchmark comparison
├── test_chatbot.py        # Unit tests for search & intent classification
├── test_agent.py          # Unit tests for LangGraph agent
├── test_semantic.py       # Unit tests for semantic recommender
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Sparse Retrieval | Okapi BM25 (custom implementation) |
| Dense Retrieval | sentence-transformers / all-MiniLM-L6-v2 |
| Re-ranking | cross-encoder / ms-marco-MiniLM-L-6-v2 |
| Recommendations | TF-IDF + Cosine Similarity, Persona Embeddings |
| Agent Framework | LangGraph (LangChain) |
| NLP | Regex intent classifier, Levenshtein distance |
| Data | Pandas, NumPy, scikit-learn |
