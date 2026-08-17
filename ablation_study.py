#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ablation Study: Comparing Retrieval Strategies
===============================================

Runs the 15 benchmark queries through 5 retrieval strategies and
produces a scientific comparison table with IR metrics.

Strategies compared:
  1. BM25 only (sparse retrieval)
  2. Dense Embeddings only (semantic retrieval)
  3. Hybrid (BM25 + Dense + RRF) without re-ranking
  4. Hybrid + Query Expansion
  5. Hybrid + Query Expansion + Cross-Encoder Re-ranking (full pipeline)
"""

import sys
import os
import time
import math

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from colorama import init as colorama_init, Fore, Style

from library_chatbot import (
    load_catalog, SearchIndex, RecommendationEngine,
    SemanticRecommender, HybridRetriever, CrossEncoderReranker, QueryExpander,
    RetrievalEvaluator, BENCHMARK_QUERIES
)

colorama_init()


# ══════════════════════════════════════════════════════════════════
#  IR METRIC FUNCTIONS (re-used from RetrievalEvaluator)
# ══════════════════════════════════════════════════════════════════

def precision_at_k(rel_vec, k):
    top_k = rel_vec[:k]
    return sum(top_k) / len(top_k) if top_k else 0.0

def recall_at_k(rel_vec, k, total_relevant):
    if total_relevant == 0:
        return 0.0
    return sum(rel_vec[:k]) / total_relevant

def reciprocal_rank(rel_vec):
    for i, rel in enumerate(rel_vec):
        if rel:
            return 1.0 / (i + 1)
    return 0.0

def average_precision(rel_vec, total_relevant):
    if total_relevant == 0:
        return 0.0
    cumsum = 0
    ap = 0.0
    for i, rel in enumerate(rel_vec):
        if rel:
            cumsum += 1
            ap += cumsum / (i + 1)
    return ap / total_relevant

def ndcg_at_k(rel_vec, k):
    def dcg(rels):
        return sum(r / math.log2(i + 2) for i, r in enumerate(rels))
    actual = dcg(rel_vec[:k])
    n_rel = sum(rel_vec[:k])
    ideal = dcg([1] * n_rel + [0] * (k - n_rel))
    return actual / ideal if ideal > 0 else 0.0

def is_relevant(record, keywords):
    title = record.get('title', '').lower()
    return any(kw.lower() in title for kw in keywords)

def count_total_relevant(records, keywords):
    return sum(1 for r in records
               if any(kw.lower() in r.get('title', '').lower() for kw in keywords))


# ══════════════════════════════════════════════════════════════════
#  EVALUATE A SEARCH FUNCTION
# ══════════════════════════════════════════════════════════════════

def evaluate_strategy(strategy_name, search_fn, records, k_values=(5, 10, 20)):
    """
    Run all benchmark queries through a search function and compute metrics.

    Args:
        strategy_name: Name for display
        search_fn: Callable(query, max_results) -> list of result dicts
        records: Full catalog records
        k_values: Tuple of K values to evaluate

    Returns:
        Dict with aggregated metrics
    """
    max_k = max(k_values)
    n_queries = len(BENCHMARK_QUERIES)

    all_metrics = {k: {'p': [], 'r': [], 'ndcg': []} for k in k_values}
    all_mrr = []
    all_ap = []
    query_times = []

    for bench in BENCHMARK_QUERIES:
        query = bench['query']
        keywords = bench['relevant_keywords']

        t0 = time.time()
        results = search_fn(query, max_k)
        elapsed = time.time() - t0
        query_times.append(elapsed)

        rel_vec = [1 if is_relevant(r, keywords) else 0 for r in results]
        total_rel = count_total_relevant(records, keywords)

        rr = reciprocal_rank(rel_vec)
        ap = average_precision(rel_vec, total_rel)
        all_mrr.append(rr)
        all_ap.append(ap)

        for k in k_values:
            all_metrics[k]['p'].append(precision_at_k(rel_vec, k))
            all_metrics[k]['r'].append(recall_at_k(rel_vec, k, total_rel))
            all_metrics[k]['ndcg'].append(ndcg_at_k(rel_vec, k))

    # Aggregate
    result = {
        'name': strategy_name,
        'avg_time_ms': sum(query_times) / n_queries * 1000,
    }
    for k in k_values:
        result[f'P@{k}'] = sum(all_metrics[k]['p']) / n_queries
        result[f'R@{k}'] = sum(all_metrics[k]['r']) / n_queries
        result[f'NDCG@{k}'] = sum(all_metrics[k]['ndcg']) / n_queries

    result['MRR'] = sum(all_mrr) / n_queries
    result['MAP'] = sum(all_ap) / n_queries

    return result


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

def main():
    print(f'\n{Fore.YELLOW}{Style.BRIGHT}'
          f'╔══════════════════════════════════════════════════════════════╗\n'
          f'║              ABLATION STUDY — RETRIEVAL STRATEGIES          ║\n'
          f'╚══════════════════════════════════════════════════════════════╝'
          f'{Style.RESET_ALL}\n')

    # ── Load everything ──────────────────────────────────────────
    records = load_catalog()
    idx = SearchIndex(records)
    rec_eng = RecommendationEngine(records)
    sem_rec = SemanticRecommender(records)

    print()

    # ── Build components ─────────────────────────────────────────
    ce_reranker = CrossEncoderReranker()
    q_expander = QueryExpander(sem_rec, idx) if sem_rec.ready else None

    # Build multiple hybrid configurations for ablation
    hybrid_no_rerank = HybridRetriever(idx, sem_rec)
    hybrid_with_qe = HybridRetriever(idx, sem_rec, query_expander=q_expander)
    hybrid_full = HybridRetriever(idx, sem_rec, ce_reranker, q_expander)

    print(f'\n{Fore.CYAN}Running {len(BENCHMARK_QUERIES)} benchmark queries '
          f'across 5 strategies...{Style.RESET_ALL}\n')

    # ── Define strategies ────────────────────────────────────────
    strategies = []

    # Strategy 1: BM25 only
    print(f'  {Fore.WHITE}[1/5] BM25 only ...{Style.RESET_ALL}', end=' ', flush=True)
    r = evaluate_strategy(
        'BM25 Only',
        lambda q, k: idx.search(q, max_results=k),
        records
    )
    strategies.append(r)
    print(f'{Fore.GREEN}done{Style.RESET_ALL}')

    # Strategy 2: Dense Embeddings only
    if sem_rec.ready:
        print(f'  {Fore.WHITE}[2/5] Dense Embeddings only ...{Style.RESET_ALL}', end=' ', flush=True)
        def dense_search(q, k):
            results, _ = sem_rec.recommend_by_query(q, top_k=k)
            return results or []
        r = evaluate_strategy('Dense Embeddings Only', dense_search, records)
        strategies.append(r)
        print(f'{Fore.GREEN}done{Style.RESET_ALL}')
    else:
        print(f'  {Fore.YELLOW}[2/5] Dense Embeddings: SKIPPED (not available){Style.RESET_ALL}')

    # Strategy 3: Hybrid (BM25 + Dense + RRF) — no re-ranking
    print(f'  {Fore.WHITE}[3/5] Hybrid (BM25 + Dense + RRF) ...{Style.RESET_ALL}', end=' ', flush=True)
    r = evaluate_strategy(
        'Hybrid (BM25+Dense+RRF)',
        lambda q, k: hybrid_no_rerank.search(q, max_results=k,
                                              use_expansion=False,
                                              use_reranking=False),
        records
    )
    strategies.append(r)
    print(f'{Fore.GREEN}done{Style.RESET_ALL}')

    # Strategy 4: Hybrid + Query Expansion
    if q_expander and q_expander.ready:
        print(f'  {Fore.WHITE}[4/5] Hybrid + Query Expansion ...{Style.RESET_ALL}', end=' ', flush=True)
        r = evaluate_strategy(
            'Hybrid + QE',
            lambda q, k: hybrid_with_qe.search(q, max_results=k,
                                                use_expansion=True,
                                                use_reranking=False),
            records
        )
        strategies.append(r)
        print(f'{Fore.GREEN}done{Style.RESET_ALL}')
    else:
        print(f'  {Fore.YELLOW}[4/5] Hybrid + QE: SKIPPED (expander not available){Style.RESET_ALL}')

    # Strategy 5: Full pipeline (Hybrid + QE + Cross-Encoder)
    if ce_reranker.ready:
        print(f'  {Fore.WHITE}[5/5] Full Pipeline (Hybrid + QE + CrossEncoder) ...{Style.RESET_ALL}', end=' ', flush=True)
        r = evaluate_strategy(
            'Full Pipeline',
            lambda q, k: hybrid_full.search(q, max_results=k,
                                            use_expansion=True,
                                            use_reranking=True),
            records
        )
        strategies.append(r)
        print(f'{Fore.GREEN}done{Style.RESET_ALL}')
    else:
        print(f'  {Fore.YELLOW}[5/5] Full Pipeline: SKIPPED (cross-encoder not available){Style.RESET_ALL}')

    # ══════════════════════════════════════════════════════════════
    #  PRINT RESULTS TABLE
    # ══════════════════════════════════════════════════════════════

    print(f'\n\n{Fore.CYAN}{Style.BRIGHT}'
          f'{"=" * 90}\n'
          f'  ABLATION STUDY RESULTS\n'
          f'{"=" * 90}{Style.RESET_ALL}\n')

    # Header
    metrics_to_show = ['P@5', 'P@10', 'P@20', 'NDCG@5', 'NDCG@10', 'NDCG@20', 'MRR', 'MAP']
    header = f'  {"Strategy":<30s}'
    for m in metrics_to_show:
        header += f' {m:>8s}'
    header += f' {"ms/q":>8s}'

    print(f'  {Fore.WHITE}{Style.BRIGHT}{header}{Style.RESET_ALL}')
    print(f'  {"-" * (30 + 9 * len(metrics_to_show) + 9)}')

    # Find best value for each metric (for highlighting)
    best_vals = {}
    for m in metrics_to_show:
        vals = [s.get(m, 0) for s in strategies]
        best_vals[m] = max(vals) if vals else 0

    # Rows
    for s in strategies:
        row = f'  {s["name"]:<30s}'
        for m in metrics_to_show:
            val = s.get(m, 0)
            if val == best_vals[m] and val > 0:
                row += f' {Fore.GREEN}{Style.BRIGHT}{val:8.3f}{Style.RESET_ALL}'
            else:
                row += f' {val:8.3f}'
        row += f' {s["avg_time_ms"]:7.1f}ms'
        print(row)

    print(f'\n  {Fore.WHITE}Benchmark: {len(BENCHMARK_QUERIES)} queries  |  '
          f'Catalog: {len(records):,} records{Style.RESET_ALL}')
    print(f'  {Fore.WHITE}Best values highlighted in {Fore.GREEN}green{Style.RESET_ALL}')

    # ── Per-query breakdown for best vs baseline ─────────────────
    if len(strategies) >= 2:
        baseline = strategies[0]
        best = strategies[-1]

        print(f'\n\n{Fore.CYAN}{Style.BRIGHT}'
              f'{"=" * 90}\n'
              f'  PER-QUERY COMPARISON: {baseline["name"]} vs {best["name"]}\n'
              f'{"=" * 90}{Style.RESET_ALL}\n')

        # Re-run both strategies per-query for detailed view
        for qi, bench in enumerate(BENCHMARK_QUERIES):
            query = bench['query']
            keywords = bench['relevant_keywords']
            total_rel = count_total_relevant(records, keywords)

            # Baseline
            base_results = idx.search(query, max_results=20)
            base_rel = [1 if is_relevant(r, keywords) else 0 for r in base_results]
            base_p5 = precision_at_k(base_rel, 5)
            base_ndcg10 = ndcg_at_k(base_rel, 10)

            # Full pipeline
            full_results = hybrid_full.search(query, max_results=20,
                                              use_expansion=True,
                                              use_reranking=ce_reranker.ready)
            full_rel = [1 if is_relevant(r, keywords) else 0 for r in full_results]
            full_p5 = precision_at_k(full_rel, 5)
            full_ndcg10 = ndcg_at_k(full_rel, 10)

            # Delta
            p5_delta = full_p5 - base_p5
            ndcg_delta = full_ndcg10 - base_ndcg10
            color = Fore.GREEN if p5_delta >= 0 else Fore.RED
            nd_color = Fore.GREEN if ndcg_delta >= 0 else Fore.RED

            print(f'  Q{qi+1:2d}: "{query:30s}"  '
                  f'P@5: {base_p5:.2f}→{full_p5:.2f} ({color}{p5_delta:+.2f}{Style.RESET_ALL})  '
                  f'NDCG@10: {base_ndcg10:.2f}→{full_ndcg10:.2f} ({nd_color}{ndcg_delta:+.2f}{Style.RESET_ALL})')

    print(f'\n{Fore.CYAN}{"=" * 90}{Style.RESET_ALL}')
    print(f'{Fore.GREEN}{Style.BRIGHT}Ablation study complete!{Style.RESET_ALL}\n')


if __name__ == '__main__':
    main()
