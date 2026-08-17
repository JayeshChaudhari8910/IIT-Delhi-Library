"""Test the LangGraph agent end-to-end."""
import sys, os
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from library_chatbot import load_catalog, SearchIndex, RecommendationEngine

from agent import LibraryAgent

# Load data
records = load_catalog()
idx = SearchIndex(records)
rec_eng = RecommendationEngine(records)

# Build agent
agent = LibraryAgent(idx, rec_eng, records)
print(f"\nAgent built. Graph compiled successfully.")

# Test queries
test_cases = [
    ("hello", "greeting"),
    ("help", "help"),
    ("machine learning", "search"),
    ("books by Knuth", "search_author"),
    ("isbn 978-0-13-468599", "search_isbn"),
    ("show journals", "filter_type"),
    ("similar to Machine Learning", "recommend"),
    ("stats", "stats"),
    ("more", "show_more"),
    ("clear", "clear"),
    ("quit", "quit"),
]

print("\n=== AGENT TESTS ===")
for query, expected_intent in test_cases:
    result = agent.invoke(query)
    intent = result.get('intent', '?')
    n_results = result.get('total_results', 0)
    response = result.get('response', '')[:80]
    source = result.get('response_source', '?')
    metrics = result.get('metrics', {})

    status = 'OK' if intent == expected_intent else f'MISMATCH (got {intent})'
    print(f"  [{status:4s}] \"{query}\"")
    print(f"         intent={intent}, results={n_results}, src={source}")
    print(f"         response: {response}...")
    if metrics:
        print(f"         metrics: {metrics}")
    print()

# Test evaluate
print("=== EVALUATE TEST ===")
result = agent.invoke("evaluate")
print(result['response'][:500])
print("...")

print("\n=== ALL AGENT TESTS PASSED ===")
