#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LangGraph Agent for IIT Delhi Library Chatbot
==============================================

Stateful, multi-step agentic workflow using LangGraph:

    User Query
        |
    [classify_intent] -- LLM or regex fallback
        |
    [route] -- conditional edges based on intent
        |
    +-------+-------+--------+---------+--------+
    |search |author | isbn   |recommend| filter |  stats/greet/help
    +-------+-------+--------+---------+--------+
        |       |       |         |        |
    [generate_response] -- LLM or template fallback
        |
    [log_metrics] -- IR evaluation (optional)
        |
      Response
"""

import os
import sys
import re
import json
import math
from typing import TypedDict, List, Optional, Any

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from langgraph.graph import StateGraph, END
from colorama import Fore, Style

# Import our modules
from library_chatbot import (
    SearchIndex, RecommendationEngine, RetrievalEvaluator,
    SemanticRecommender, HybridRetriever, CrossEncoderReranker, QueryExpander,
    load_catalog, classify as regex_classify, _extract_type_name, connect_planner,
    _tokenize, BENCHMARK_QUERIES
)


# ══════════════════════════════════════════════════════════════════
#  1.  STATE SCHEMA
# ══════════════════════════════════════════════════════════════════

class ChatState(TypedDict):
    """Typed state for the LangGraph agent."""
    # Input
    user_input: str

    # Intent classification
    intent: str
    query: str
    filters: dict

    # Retrieved data
    search_results: List[dict]
    total_results: int

    # Response
    response: str
    response_source: str       # 'llm' or 'template'

    # Context (conversation memory)
    last_results: List[dict]
    last_query: str
    page_offset: int

    # Metrics
    metrics: dict


# ══════════════════════════════════════════════════════════════════
#  2.  NODE FUNCTIONS
# ══════════════════════════════════════════════════════════════════

class LibraryAgent:
    """
    LangGraph-based library chatbot agent.

    Holds references to the search index, recommendation engine,
    LLM engine, and conversation state.
    """

    def __init__(self, search_index, rec_engine, records, hybrid_retriever=None, planner=None):
        self.idx = search_index
        self.rec_eng = rec_engine
        self.records = records
        self.hybrid = hybrid_retriever
        self.planner = planner      # small model: question -> query plan (None = regex only)
        self.graph = self._build_graph()

        # Persistent conversation memory
        self._last_results = []
        self._last_query = ''
        self._page_offset = 0

    # ── Node: Classify Intent ─────────────────────────────────────
    def classify_intent(self, state: ChatState) -> ChatState:
        """Full questions go to the small model, everything else (and any failure) to the regex."""
        user_input = state['user_input']

        reply = self.planner.answer(user_input) if self.planner else None
        if reply and reply.search:
            return {**state, 'intent': 'search', 'query': reply.search, 'filters': {}}
        if reply and reply.author:
            return {**state, 'intent': 'search_author', 'query': reply.author, 'filters': {}}
        if reply:
            if reply.results:
                self._last_results, self._last_query, self._page_offset = reply.results, user_input, 0
            return {
                **state,
                'intent': 'answer',
                'query': user_input,
                'filters': reply.plan,
                'search_results': reply.results,
                'total_results': len(reply.results),
                'page_offset': 0,
                'response': reply.text,
            }

        # Fallback to regex classification
        intent, data = regex_classify(user_input)

        # Map regex intents to agent intents
        intent_map = {
            'SEARCH_BOOK': 'search',
            'SEARCH_AUTHOR': 'search_author',
            'SEARCH_ISBN': 'search_isbn',
            'RECOMMEND': 'recommend',
            'LIST_TYPE': 'filter_type',
            'REFINE_TYPE': 'filter_type',
            'REFINE_PUBLISHER': 'filter_publisher',
            'REFINE_PLACE': 'filter_place',
            'SHOW_MORE': 'show_more',
            'CLEAR': 'clear',
            'STATS': 'stats',
            'EVALUATE': 'evaluate',
            'GREETING': 'greeting',
            'HELP': 'help',
            'QUIT': 'quit',
        }

        mapped_intent = intent_map.get(intent, 'search')

        # Extract query from data or raw input
        query = data or user_input
        if mapped_intent == 'search':
            query = re.sub(
                r'\b(search|find|look\s*for|books?\s*(on|about)|show\s*me|'
                r'i\s*(want|need|am looking)\s*(for)?|please|can you)\b',
                '', query, flags=re.I
            ).strip() or user_input

        # Extract filters from intent
        filters = {}
        if mapped_intent == 'filter_type':
            filters['type'] = _extract_type_name(data or user_input)
        elif mapped_intent == 'filter_publisher':
            pub = data or ''
            pub = re.sub(r'\b(publisher|by|filter|narrow|refine)\b', '', pub, flags=re.I).strip()
            filters['publisher'] = pub
        elif mapped_intent == 'filter_place':
            place = data or ''
            place = re.sub(r'\b(place|location|city|from|filter|narrow|refine)\b', '', place, flags=re.I).strip()
            filters['place'] = place

        return {
            **state,
            'intent': mapped_intent,
            'query': query,
            'filters': filters,
        }

    # ── Node: Search Books (Hybrid Pipeline) ───────────────────────
    def search_books(self, state: ChatState) -> ChatState:
        """Search the catalog using hybrid retrieval (BM25 + Dense + RRF)."""
        query = state['query']

        # Use hybrid retriever if available, else fall back to BM25
        if self.hybrid:
            results = self.hybrid.search(query, max_results=50)
        else:
            results = self.idx.search(query, max_results=50)

        if not results:
            # Try spell correction
            suggestion = self.idx.suggest_query(query)
            if suggestion and suggestion != query:
                if self.hybrid:
                    results = self.hybrid.search(suggestion, max_results=50)
                else:
                    results = self.idx.search(suggestion, max_results=50)
                if results:
                    query = suggestion

        self._last_results = results
        self._last_query = query
        self._page_offset = 0

        return {
            **state,
            'query': query,
            'search_results': results,
            'total_results': len(results),
            'last_results': results,
            'last_query': query,
            'page_offset': 0,
        }

    # ── Node: Search Author ───────────────────────────────────────
    def search_author(self, state: ChatState) -> ChatState:
        """Search by author name."""
        results = self.idx.search_author(state['query'], max_results=50)

        self._last_results = results
        self._last_query = state['query']
        self._page_offset = 0

        return {
            **state,
            'search_results': results,
            'total_results': len(results),
            'last_results': results,
            'page_offset': 0,
        }

    # ── Node: Search ISBN ─────────────────────────────────────────
    def search_isbn(self, state: ChatState) -> ChatState:
        """Search by ISBN."""
        isbn = re.sub(r'[^\dXx\-]', '', state['query'])
        results = self.idx.search_isbn(isbn)

        return {
            **state,
            'search_results': results,
            'total_results': len(results),
        }

    # ── Node: Recommend ───────────────────────────────────────────
    def recommend_similar(self, state: ChatState) -> ChatState:
        """Find similar books using TF-IDF cosine similarity."""
        title = state['query']
        title = re.sub(r'\b(similar|to|recommend|like|books?|related)\b', '', title, flags=re.I).strip()

        results, err = self.rec_eng.recommend(title, top_k=10)

        return {
            **state,
            'search_results': results or [],
            'total_results': len(results) if results else 0,
            'response': err if err else '',
        }

    # ── Node: Filter ──────────────────────────────────────────────
    def filter_results(self, state: ChatState) -> ChatState:
        """Apply faceted filters on previous results or full catalog."""
        filters = state.get('filters', {})
        source = self._last_results if self._last_results else None

        results = []
        if filters.get('type'):
            results = self.idx.filter_type(filters['type'], source)
        elif filters.get('publisher'):
            results = self.idx.filter_publisher(filters['publisher'], source)
        elif filters.get('place'):
            results = self.idx.filter_place(filters['place'], source)

        self._last_results = results
        self._page_offset = 0

        return {
            **state,
            'search_results': results,
            'total_results': len(results),
            'last_results': results,
            'page_offset': 0,
        }

    # ── Node: Show More ───────────────────────────────────────────
    def show_more(self, state: ChatState) -> ChatState:
        """Paginate to next page of results."""
        self._page_offset += 5
        return {
            **state,
            'search_results': self._last_results,
            'total_results': len(self._last_results),
            'page_offset': self._page_offset,
        }

    # ── Node: Generate Response ───────────────────────────────────
    def generate_response(self, state: ChatState) -> ChatState:
        """Generate response using templates."""
        intent = state['intent']
        results = state.get('search_results', [])
        query = state.get('query', '')

        # Template-based responses (fallback or for non-search intents)
        response = self._template_response(state)

        return {
            **state,
            'response': response,
            'response_source': 'template',
        }

    # ── Node: Static Responses ────────────────────────────────────
    def handle_static(self, state: ChatState) -> ChatState:
        """Handle greeting, help, stats, quit, clear, evaluate."""
        intent = state['intent']

        if intent == 'greeting':
            response = "Hello! Welcome to the IIT Delhi Library chatbot. Type 'help' to see what I can do."
        elif intent == 'help':
            response = (
                "I can help you with:\n"
                "  - Search: 'machine learning', 'books on algorithms'\n"
                "  - Author: 'books by Knuth'\n"
                "  - ISBN: 'isbn 978-0-13-468599'\n"
                "  - Filter: 'show journals', 'filter by Springer', 'narrow to theses'\n"
                "  - Recommend: 'similar to Machine Learning'\n"
                "  - Navigate: 'more', 'clear'\n"
                "  - Info: 'stats', 'evaluate', 'help', 'quit'"
            )
        elif intent == 'stats':
            response = self._stats_response()
        elif intent == 'evaluate':
            response = self._evaluate_response()
        elif intent == 'clear':
            self._last_results = []
            self._last_query = ''
            self._page_offset = 0
            response = "Cleared. Ready for a new search."
        elif intent == 'quit':
            response = "Goodbye! Happy reading!"
        else:
            response = "I'm not sure what you mean. Type 'help' for available commands."

        return {
            **state,
            'response': response,
            'response_source': 'template',
        }

    # ── Node: Log Metrics ─────────────────────────────────────────
    def log_metrics(self, state: ChatState) -> ChatState:
        """Log retrieval metrics for this query (if applicable)."""
        intent = state['intent']
        results = state.get('search_results', [])

        metrics = {
            'intent': intent,
            'query': state.get('query', ''),
            'num_results': len(results),
            'response_source': state.get('response_source', 'unknown'),
        }

        # If search intent, compute per-query metrics
        if intent == 'search' and results:
            # Check how many results have the query words in title
            query_tokens = set(_tokenize(state.get('query', '')))
            relevant = sum(1 for r in results[:10]
                          if any(qt in r.get('title', '').lower() for qt in query_tokens))
            metrics['precision_at_10_approx'] = relevant / min(10, len(results))

        return {
            **state,
            'metrics': metrics,
        }

    # ── Helper: Template response ─────────────────────────────────
    def _template_response(self, state):
        """Generate a template-based response for search results."""
        results = state.get('search_results', [])
        query = state.get('query', '')
        intent = state['intent']
        page = state.get('page_offset', 0)
        PAGE_SIZE = 5

        if state.get('response') and not results:
            return state['response']  # Error message from recommend, etc.

        if not results:
            suggestion = self.idx.suggest_query(query)
            if suggestion and suggestion != query:
                return f'No results for "{query}". Did you mean: "{suggestion}"?'
            return f'No results for "{query}". Try different keywords.'

        # Format paginated results
        start = page
        end = min(start + PAGE_SIZE, len(results))
        total_pages = math.ceil(len(results) / PAGE_SIZE)
        current_page = (page // PAGE_SIZE) + 1

        lines = [f"Showing {start+1}-{end} of {len(results)} results (page {current_page}/{total_pages}):\n"]
        if intent == 'answer':
            lines.insert(0, state['response'])
        for i in range(start, end):
            r = results[i]
            line = f"  [{i+1}] {r['title']}"
            if r.get('_score') is not None:
                line += f"  [{r['_score']*100:.0f}%]"
            if r.get('_similarity') is not None:
                line += f"  [similarity: {r['_similarity']*100:.1f}%]"
            if r.get('author'):
                line += f"\n      Author: {r['author']}"
            meta_parts = []
            if r.get('publisher'):
                meta_parts.append(f"Publisher: {r['publisher']}")
            if r.get('type'):
                meta_parts.append(f"Type: {r['type']}")
            if meta_parts:
                line += f"\n      {' | '.join(meta_parts)}"
            if r.get('summary'):
                line += f"\n      Summary: {r['summary'][:150]}..."
            lines.append(line)

        if end < len(results):
            lines.append(f"\n  Type 'more' for next {min(PAGE_SIZE, len(results) - end)} results.")

        return '\n'.join(lines)

    def _stats_response(self):
        """Generate catalog statistics string."""
        from collections import defaultdict
        types = defaultdict(int)
        n_sum = 0
        for r in self.records:
            types[r.get('type') or 'Unknown'] += 1
            if r.get('summary'):
                n_sum += 1

        lines = [f"Catalog Statistics:"]
        lines.append(f"  Total unique records: {len(self.records):,}")
        lines.append(f"  Records with summaries: {n_sum:,}")
        lines.append(f"  By type:")
        for t, c in sorted(types.items(), key=lambda x: -x[1]):
            lines.append(f"    {t:20s} {c:>7,}")
        return '\n'.join(lines)

    def _evaluate_response(self):
        """Run IR benchmark and return formatted results."""
        evaluator = RetrievalEvaluator(self.idx, self.records)

        k_values = (5, 10, 20)
        max_k = max(k_values)
        n_queries = len(BENCHMARK_QUERIES)

        all_metrics = {k: {'p': [], 'r': [], 'ndcg': []} for k in k_values}
        all_mrr, all_ap = [], []

        lines = ["Retrieval Evaluation Benchmark",
                 f"Queries: {n_queries}  |  K values: {list(k_values)}",
                 ""]

        for qi, bench in enumerate(BENCHMARK_QUERIES):
            results = self.idx.search(bench['query'], max_results=max_k)
            rel_vec = [1 if any(kw.lower() in r.get('title','').lower()
                               for kw in bench['relevant_keywords']) else 0
                       for r in results]
            total_rel = sum(1 for r in self.records
                          if any(kw.lower() in r.get('title','').lower()
                                for kw in bench['relevant_keywords']))

            rr = evaluator.reciprocal_rank(rel_vec)
            ap = evaluator.average_precision(rel_vec, total_rel)
            all_mrr.append(rr)
            all_ap.append(ap)

            parts = []
            for k in k_values:
                p = evaluator.precision_at_k(rel_vec, k)
                r = evaluator.recall_at_k(rel_vec, k, total_rel)
                n = evaluator.ndcg_at_k(rel_vec, k)
                all_metrics[k]['p'].append(p)
                all_metrics[k]['r'].append(r)
                all_metrics[k]['ndcg'].append(n)
                parts.append(f"P@{k}={p:.2f}")

            lines.append(f"  Q{qi+1}: \"{bench['query']}\" -> {' | '.join(parts)} | RR={rr:.2f}")

        lines.append("")
        lines.append("Aggregate Scores:")
        for k in k_values:
            p = sum(all_metrics[k]['p']) / n_queries
            r = sum(all_metrics[k]['r']) / n_queries
            n = sum(all_metrics[k]['ndcg']) / n_queries
            lines.append(f"  @{k}: Precision={p:.3f}  Recall={r:.3f}  NDCG={n:.3f}")

        mrr = sum(all_mrr) / n_queries
        map_s = sum(all_ap) / n_queries
        lines.append(f"  MRR={mrr:.3f}  MAP={map_s:.3f}")

        return '\n'.join(lines)

    # ── Routing function ──────────────────────────────────────────
    def _route_by_intent(self, state: ChatState) -> str:
        """Route to the appropriate node based on classified intent."""
        intent = state['intent']

        if intent in ('search',):
            return 'search_books'
        elif intent == 'answer':
            return 'respond'            # the plan has already been run
        elif intent == 'search_author':
            return 'search_author'
        elif intent == 'search_isbn':
            return 'search_isbn'
        elif intent == 'recommend':
            return 'recommend'
        elif intent in ('filter_type', 'filter_publisher', 'filter_place'):
            return 'filter'
        elif intent == 'show_more':
            return 'show_more'
        elif intent in ('greeting', 'help', 'stats', 'evaluate', 'clear', 'quit'):
            return 'static'
        else:
            return 'search_books'  # default fallback

    # ── Build Graph ───────────────────────────────────────────────
    def _build_graph(self):
        """Build and compile the LangGraph state graph."""
        graph = StateGraph(ChatState)

        # Add nodes
        graph.add_node("classify", self.classify_intent)
        graph.add_node("search_books", self.search_books)
        graph.add_node("search_author", self.search_author)
        graph.add_node("search_isbn", self.search_isbn)
        graph.add_node("recommend", self.recommend_similar)
        graph.add_node("filter", self.filter_results)
        graph.add_node("show_more", self.show_more)
        graph.add_node("respond", self.generate_response)
        graph.add_node("static", self.handle_static)
        graph.add_node("log_metrics", self.log_metrics)

        # Set entry point
        graph.set_entry_point("classify")

        # Conditional routing from classify
        graph.add_conditional_edges(
            "classify",
            self._route_by_intent,
            {
                "search_books": "search_books",
                "search_author": "search_author",
                "search_isbn": "search_isbn",
                "recommend": "recommend",
                "filter": "filter",
                "show_more": "show_more",
                "static": "static",
                "respond": "respond",
            }
        )

        # All retrieval nodes → respond → log → END
        for node in ["search_books", "search_author", "search_isbn",
                      "recommend", "filter", "show_more"]:
            graph.add_edge(node, "respond")

        graph.add_edge("respond", "log_metrics")
        graph.add_edge("static", "log_metrics")
        graph.add_edge("log_metrics", END)

        return graph.compile()

    # ── Public API ────────────────────────────────────────────────
    def invoke(self, user_input: str) -> dict:
        """
        Process a user query through the full LangGraph pipeline.

        Returns the final state dict with 'response', 'metrics', etc.
        """
        initial_state = {
            'user_input': user_input,
            'intent': '',
            'query': '',
            'filters': {},
            'search_results': [],
            'total_results': 0,
            'response': '',
            'response_source': '',
            'last_results': [],
            'last_query': '',
            'page_offset': self._page_offset,
            'metrics': {},
        }
        return self.graph.invoke(initial_state)

    def get_graph_visualization(self):
        """Return the graph as a mermaid diagram string."""
        try:
            return self.graph.get_graph().draw_mermaid()
        except Exception:
            return None


# ══════════════════════════════════════════════════════════════════
#  MAIN — Interactive REPL using the LangGraph agent
# ══════════════════════════════════════════════════════════════════

def main():
    """Run the LangGraph agent in interactive terminal mode."""
    from colorama import init as colorama_init
    colorama_init()

    print(f"""
{Fore.YELLOW}{Style.BRIGHT}+==============================================================+
|      IIT Delhi Central Library — AI Agent Chatbot            |
|      Powered by LangGraph + Hybrid IR Pipeline               |
+==============================================================+{Style.RESET_ALL}
""")

    # Load data
    records = load_catalog()
    idx = SearchIndex(records)
    rec_eng = RecommendationEngine(records)
    sem_rec = SemanticRecommender(records)

    # Build hybrid retrieval pipeline
    ce_reranker = CrossEncoderReranker()
    q_expander = QueryExpander(sem_rec, idx) if sem_rec.ready else None
    hybrid = HybridRetriever(idx, sem_rec, ce_reranker, q_expander)

    # Build agent
    agent = LibraryAgent(idx, rec_eng, records, hybrid_retriever=hybrid,
                         planner=connect_planner(records))

    print(f"  {Fore.GREEN}{Style.BRIGHT}Ready!{Style.RESET_ALL} "
          f"Pipeline: {Fore.CYAN}{hybrid.mode}{Style.RESET_ALL}  |  "
          f"{len(records):,} books\n")

    # Visualize graph
    mermaid = agent.get_graph_visualization()
    if mermaid:
        print(f"  {Fore.WHITE}LangGraph topology:{Style.RESET_ALL}")
        print(f"  {Fore.CYAN}classify -> route -> [search|author|isbn|recommend|filter|static] -> respond -> log -> END{Style.RESET_ALL}\n")

    # REPL
    while True:
        try:
            user_input = input(f'{Fore.YELLOW}  >> {Style.RESET_ALL}').strip()
        except (EOFError, KeyboardInterrupt):
            print(f'\n  {Fore.CYAN}Goodbye!{Style.RESET_ALL}')
            break

        if not user_input:
            continue

        # Invoke the LangGraph agent
        result = agent.invoke(user_input)

        # Print response
        response = result.get('response', '')
        source = result.get('response_source', '')
        intent = result.get('intent', '')
        metrics = result.get('metrics', {})

        if response:
            # Color based on source
            if source == 'llm':
                print(f"\n  {Fore.GREEN}[LLM]{Style.RESET_ALL} {response}\n")
            else:
                print(f"\n  {response}\n")

        # Show metrics summary (subtle)
        if metrics.get('precision_at_10_approx') is not None:
            p10 = metrics['precision_at_10_approx']
            print(f"  {Fore.WHITE}[metrics: intent={intent}, n={metrics.get('num_results',0)}, "
                  f"P@10~{p10:.1%}, src={source}]{Style.RESET_ALL}\n")

        # Handle quit
        if intent == 'quit':
            break


if __name__ == '__main__':
    main()
