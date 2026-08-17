"""Quick test of the semantic recommender."""
import sys, os
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from library_chatbot import load_catalog, SemanticRecommender

# Load data (takes ~11s)
records = load_catalog()

# Build semantic recommender (first run encodes 156K books, then caches)
sem = SemanticRecommender(records)

if not sem.ready:
    print("Semantic recommender not ready!")
    sys.exit(1)

# Test queries - these should find semantically related books
test_queries = [
    "vector space",
    "neural networks",
    "water pollution",
    "indian economy",
    "quantum computing",
]

for query in test_queries:
    results, err = sem.recommend_by_query(query, top_k=5)
    print(f'\n=== Recommend: "{query}" ===')
    if err:
        print(f"  Error: {err}")
    else:
        for r in results:
            sim_pct = r['_similarity'] * 100
            print(f"  [{sim_pct:5.1f}%] {r['title'][:70]}")

print("\n=== SEMANTIC RECOMMENDER TEST DONE ===")
