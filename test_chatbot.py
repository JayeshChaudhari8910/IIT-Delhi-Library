"""Smoke test for library_chatbot.py — verifies all core components."""
import sys, os
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from library_chatbot import load_catalog, SearchIndex, RecommendationEngine, classify

# 1. Load data
records = load_catalog()
print(f'\n=== LOADED {len(records)} records ===')
assert len(records) > 100000, f'Expected 100K+ records, got {len(records)}'

# 2. Build index
idx = SearchIndex(records)
print(f'=== INDEX: {len(idx.vocab)} tokens ===')
assert len(idx.vocab) > 10000, f'Expected 10K+ tokens, got {len(idx.vocab)}'

# 3. Test intent classification
tests = {
    'hello':                                 'GREETING',
    'help':                                  'HELP',
    'find books on machine learning':        'SEARCH_BOOK',
    'books by Cormen':                       'SEARCH_AUTHOR',
    'isbn 978-0-13-468599':                  'SEARCH_ISBN',
    'show journals':                         'LIST_TYPE',
    'similar to Introduction to diffraction':'RECOMMEND',
    'more':                                  'SHOW_MORE',
    'stats':                                 'STATS',
    'quit':                                  'QUIT',
    'narrow to theses':                      'REFINE_TYPE',
}
print('\n=== INTENT TESTS ===')
for text, expected in tests.items():
    intent, data = classify(text)
    status = 'OK' if intent == expected else f'FAIL (got {intent})'
    print(f'  [{status:4s}] "{text}" -> {intent} | {data}')
    assert intent == expected, f'Intent mismatch for "{text}": expected {expected}, got {intent}'

# 4. Test keyword search
print('\n=== SEARCH: machine learning ===')
results = idx.search('machine learning', max_results=5)
print(f'  Found {len(results)} results')
for r in results:
    print(f'  - {r["title"][:70]}')
assert len(results) > 0, 'Expected search results for "machine learning"'

# 5. Test author search
print('\n=== AUTHOR SEARCH ===')
results = idx.search_author('Knuth', max_results=5)
print(f'  Found {len(results)} results for Knuth')
for r in results:
    print(f'  - {r["title"][:70]} | {r.get("author", "?")}')

# 6. Test spell correction
print('\n=== SPELL CORRECTION ===')
for word in ['machne', 'lerning', 'algorthm', 'compter']:
    fix = idx.spell_correct(word)
    print(f'  "{word}" -> "{fix}"')

# 7. Test query correction
print('\n=== QUERY CORRECTION ===')
for q in ['machne lerning', 'algorthms']:
    fix = idx.suggest_query(q)
    print(f'  "{q}" -> "{fix}"')

# 8. Test type filter
print('\n=== FILTER BY TYPE ===')
for t in ['Book', 'Journal', 'Thesis', 'eBook']:
    results = idx.filter_type(t)
    print(f'  {t}: {len(results)} records')

# 9. Test publisher filter
print('\n=== FILTER BY PUBLISHER ===')
results = idx.filter_publisher('Springer')
print(f'  Springer: {len(results)} records')

# 10. Test recommendation engine
rec_eng = RecommendationEngine(records)
print('\n=== RECOMMENDATIONS ===')
results, err = rec_eng.recommend('Introduction to diffraction', top_k=3)
if err:
    print(f'  Note: {err}')
else:
    for r in results:
        print(f'  - {r["title"][:60]} | similarity={r["_similarity"]:.3f}')

# 11. Test search scores are attached
print('\n=== SEARCH SCORES ===')
results = idx.search('machine learning', max_results=5)
for r in results:
    print(f'  - {r["title"][:50]:50s} | score={r.get("_score", "MISSING"):.2f} (raw={r.get("_raw_score", "?")})')
assert all('_score' in r for r in results), 'Missing _score in search results'
print('  Scores attached: OK')

# 12. Run retrieval evaluation benchmark
from library_chatbot import RetrievalEvaluator
print('\n=== RETRIEVAL EVALUATION ===')
evaluator = RetrievalEvaluator(idx, records)
evaluator.run_benchmark(k_values=(5, 10, 20))

print(f'\n=== ALL TESTS PASSED ===')
