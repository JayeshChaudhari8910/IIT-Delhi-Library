#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IIT Delhi Central Library — Rule-Based Terminal Chatbot
=======================================================

Features:
  • Fuzzy search (Levenshtein) across title / author / publisher
  • Spell correction ("Did you mean …?")
  • Intent classification (regex-based, 12+ intents)
  • Faceted filtering by item type, publisher, publication place
  • Conversation memory: "show more", "filter those by …", "narrow to …"
  • TF-IDF book recommendations ("books similar to …")
  • Colored, paginated terminal output

Data: reads koha_books_export.csv (302K) + datatofeedmodel.csv (summaries).
No web UI.  No LLM calls at runtime.  Pure rule-based.
"""

import os
import re
import sys
import time
import math
import difflib
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from colorama import init as colorama_init, Fore, Style

# Force UTF-8 output on Windows (avoids cp1252 UnicodeEncodeError)
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stdin.reconfigure(encoding='utf-8', errors='replace')

# ── Paths ──────────────────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
MAIN_CSV         = os.path.join(BASE_DIR, 'koha_books_export.csv')
SUMMARY_CSV      = os.path.join(BASE_DIR, 'datatofeedmodel.csv')
PAGE_SIZE        = 5

# Item-type code → human label
ITEM_TYPE_MAP = {
    'C': 'Book', 'c': 'Book', 'BK': 'Book',
    'J': 'Journal',
    'T': 'Thesis', 'TH': 'Thesis',
    'EB': 'eBook',
    'BB': 'Bound Volume',
    'R':  'Reference',
    'CD': 'CD/DVD',
    'H':  'Hindi Book',
}


# ══════════════════════════════════════════════════════════════════
#  1.  DATA LOADING & CLEANING (vectorized — 10-20× faster)
# ══════════════════════════════════════════════════════════════════

_NULL_VALUES = {'\\N', '', 'nan', 'NaN', 'None'}


_ROMAN = r'(?:[ivxlcdm]+\s*[,;.\-]?\s*)?'
_PAGES_LABELLED = re.compile(_ROMAN + r'(\d+)\s*(?:pages|page|pg|pp|ps|p)\b', re.I)
_PAGES_ROMAN    = re.compile(r'[ivxlcdm]+\s*[,;.\-]?\s*(\d+)\.?', re.I)
_PAGES_BARE     = re.compile(r'(\d+)\.?')
_PAGES_ONLINE   = re.compile(r'online resource\s*\(' + _ROMAN + r'(\d+)\s*p', re.I)


def _page_count(text):
    """Page count from one catalog cell, or None if it isn't clearly one."""
    if not isinstance(text, str):
        return None
    text = text.strip()
    if re.search(r'\(\s*v(?:ol)?\s*[.\d]', text, re.I):          # "792p. (v.1); 928p. (v.2)"
        return None
    m = _PAGES_ONLINE.search(text) or _PAGES_LABELLED.match(text) or _PAGES_ROMAN.fullmatch(text)
    if not m:
        m = _PAGES_BARE.fullmatch(text)
        # Unlabelled numbers in this range are mostly publication years
        if m and 1800 <= int(m.group(1)) <= 2030:
            return None
    if not m:
        return None
    n = int(m.group(1))
    return n if 10 <= n <= 5000 else None


def parse_pages(illustration, pages):
    """The export keeps most page counts in Illustration; Pages is the fallback."""
    n = _page_count(illustration)
    return n if n is not None else _page_count(pages)


def load_catalog():
    """Load main CSV + summaries, deduplicate, return list[dict]."""
    print(f'{Fore.CYAN}Loading catalog ...{Style.RESET_ALL}', end=' ', flush=True)
    t0 = time.time()
    df = pd.read_csv(MAIN_CSV, low_memory=False,
                     dtype=str, na_values=['\\N'],
                     keep_default_na=True)
    print(f'{len(df):,} rows', end=' -> ', flush=True)

    # Strip whitespace from all string columns
    for col in df.columns:
        df[col] = df[col].str.strip()

    # Replace empty strings with NaN
    df.replace('', pd.NA, inplace=True)

    # Drop rows with no title
    df.dropna(subset=['Title'], inplace=True)

    # Deduplicate by lowercase title+author
    df['_dedup'] = df['Title'].str.lower() + '|||' + df['Author'].fillna('').str.lower()
    df.drop_duplicates(subset='_dedup', keep='first', inplace=True)
    df.drop(columns=['_dedup'], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Map item types
    df['ItemTypeLabel'] = df['Item Type'].map(ITEM_TYPE_MAP).fillna(df['Item Type'])

    # Load summaries keyed by lowercase title
    summaries = {}
    if os.path.exists(SUMMARY_CSV):
        dfs = pd.read_csv(SUMMARY_CSV, low_memory=False)
        for _, r in dfs.iterrows():
            t = r.get('Title')
            s = r.get('FINAL_SUMMARY')
            if pd.notna(t) and pd.notna(s) and str(s).strip() != 'NO USABLE SUMMARY FOUND':
                summaries[str(t).strip().lower()] = str(s).strip()

    # itertuples() can't expose column names containing spaces
    df.rename(columns={'Publication Place': 'Place'}, inplace=True)

    # Build records list
    records = []
    for i, row in enumerate(df.itertuples(index=False)):
        title = row.Title
        summary = summaries.get(title.lower()) if title else None
        records.append({
            'id':        i,
            'title':     title,
            'author':    row.Author if pd.notna(row.Author) else None,
            'isbn':      row.ISBN if pd.notna(row.ISBN) else None,
            'publisher': row.Publisher if pd.notna(row.Publisher) else None,
            'type':      row.ItemTypeLabel if pd.notna(row.ItemTypeLabel) else None,
            'pages':     parse_pages(row.Illustration, row.Pages),
            'place':     row.Place if pd.notna(row.Place) else None,
            'summary':   summary,
        })

    elapsed = time.time() - t0
    print(f'{Fore.GREEN}{len(records):,} unique records{Style.RESET_ALL} '
          f'({len(summaries)} with summaries) [{elapsed:.1f}s]')
    return records


# ══════════════════════════════════════════════════════════════════
#  2.  SEARCH INDEX
# ══════════════════════════════════════════════════════════════════

_STOP = frozenset(
    'a an the and or of in on to for with by at is it its from as this that '
    'be are was were been has have had do does did not but if so no all can '
    'will may each than too also into very more other some such only over '
    'about up after before between through during without again further then '
    'once here there when where how who which what whose why'.split()
)

def _tokenize(text):
    """Lowercase, keep alphanumerics, remove stop words."""
    if not text:
        return []
    return [w for w in re.findall(r'[a-z0-9]+', text.lower()) if w not in _STOP and len(w) > 1]


class SearchIndex:
    """
    Inverted index with Okapi BM25 scoring, fuzzy search & spell correction.

    BM25 Parameters:
        k1 = 1.5  (term frequency saturation)
        b  = 0.75 (document length normalization)

    Field weighting:
        title match   → 2.0× BM25 boost
        author match  → 1.5× BM25 boost
        other fields  → 1.0× (no boost)
    """

    # BM25 hyperparameters
    BM25_K1 = 1.5
    BM25_B  = 0.75

    # Field boost weights
    TITLE_BOOST  = 2.0
    AUTHOR_BOOST = 1.5

    # Typo detection. The catalog itself contains misspellings, so a word being
    # in the vocabulary doesn't prove it is correct: a rare word is treated as a
    # typo when a word one edit away is far more common.
    TYPO_MAX_DF    = 20    # words in more documents than this are trusted
    TYPO_DF_RATIO  = 50    # how much more common the neighbour must be
    TYPO_MIN_LEN   = 4     # shorter words have too many neighbours

    def __init__(self, records):
        t0 = time.time()
        print(f'{Fore.CYAN}Building search index …{Style.RESET_ALL}', end=' ', flush=True)

        self.records = records
        self.N = len(records)       # total number of documents

        # Inverted index: token → set of record ids
        self.inv_idx = defaultdict(set)
        # Document frequency: token → number of documents containing it
        self.df = defaultdict(int)
        # Token frequency (for spell correction weighting)
        self.token_freq = {}

        # Per-record token sets for field-level matching
        self.title_tokens  = []
        self.author_tokens = []
        self.all_tokens    = []

        # Per-record term frequency dicts for BM25
        self.title_tf  = []     # list of {token: count} for title
        self.author_tf = []     # list of {token: count} for author
        self.all_tf    = []     # list of {token: count} for all fields

        # Document lengths (token count) for BM25 length normalization
        self.doc_lengths = []

        # Global vocabulary for spell correction
        self.vocab = set()

        for rec in records:
            rid = rec['id']
            tt = _tokenize(rec['title'])
            at = _tokenize(rec['author'])
            pt = _tokenize(rec['publisher'])
            lt = _tokenize(rec['place'])

            # Token sets (for field membership checks)
            tt_set = set(tt)
            at_set = set(at)
            all_t = set(tt + at + pt + lt)
            self.title_tokens.append(tt_set)
            self.author_tokens.append(at_set)
            self.all_tokens.append(all_t)

            # Term frequency dicts
            tt_tf = defaultdict(int)
            for w in tt:
                tt_tf[w] += 1
            at_tf = defaultdict(int)
            for w in at:
                at_tf[w] += 1
            all_words = tt + at + pt + lt
            all_tf = defaultdict(int)
            for w in all_words:
                all_tf[w] += 1

            self.title_tf.append(dict(tt_tf))
            self.author_tf.append(dict(at_tf))
            self.all_tf.append(dict(all_tf))
            self.doc_lengths.append(len(all_words))

            # Inverted index & vocabulary
            for tok in all_t:
                self.inv_idx[tok].add(rid)
                self.vocab.add(tok)
                self.token_freq[tok] = self.token_freq.get(tok, 0) + 1

            # Document frequency (count unique tokens per doc)
            for tok in all_t:
                self.df[tok] += 1

        # Average document length for BM25
        self.avgdl = sum(self.doc_lengths) / self.N if self.N > 0 else 1.0

        # Pre-compute IDF for each term: log((N - df + 0.5) / (df + 0.5) + 1)
        self.idf = {}
        for term, df_val in self.df.items():
            self.idf[term] = math.log((self.N - df_val + 0.5) / (df_val + 0.5) + 1.0)

        # Sort vocabulary list for efficient iteration
        self.vocab_list = sorted(self.vocab)
        self._typo_cache = {}

        elapsed = time.time() - t0
        print(f'{Fore.GREEN}{len(self.vocab):,} unique tokens{Style.RESET_ALL} '
              f'(avgdl={self.avgdl:.1f}) [{elapsed:.1f}s]')

    # ── BM25 scoring for a single (query_token, document) pair ────
    def _bm25_term_score(self, term, rid, idf_val=None):
        """
        Compute BM25 score for a single term in a single document.

        Uses field-specific term frequency with boost weighting.
        `idf_val` overrides the term's own IDF (used for misspellings).
        """
        # Get IDF (default 0 for unknown terms)
        if idf_val is None:
            idf_val = self.idf.get(term, 0.0)
        if idf_val <= 0:
            return 0.0

        # Field-weighted term frequency
        tf_title  = self.title_tf[rid].get(term, 0)
        tf_author = self.author_tf[rid].get(term, 0)
        tf_all    = self.all_tf[rid].get(term, 0)

        # Boosted TF: prioritize title > author > other
        tf = (tf_title * self.TITLE_BOOST +
              tf_author * self.AUTHOR_BOOST +
              max(0, tf_all - tf_title - tf_author) * 1.0)

        # Document length
        dl = self.doc_lengths[rid]

        # BM25 formula
        k1, b = self.BM25_K1, self.BM25_B
        numerator = tf * (k1 + 1)
        denominator = tf + k1 * (1 - b + b * dl / self.avgdl)

        return idf_val * numerator / denominator

    # ── Levenshtein distance ──────────────────────────────────────
    @staticmethod
    def _levenshtein(s1, s2):
        if len(s1) < len(s2):
            return SearchIndex._levenshtein(s2, s1)
        if len(s2) == 0:
            return len(s1)
        prev_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            curr_row = [i + 1]
            for j, c2 in enumerate(s2):
                cost = 0 if c1 == c2 else 1
                curr_row.append(min(
                    curr_row[j] + 1,
                    prev_row[j + 1] + 1,
                    prev_row[j] + cost
                ))
            prev_row = curr_row
        return prev_row[-1]

    # ── Typo detection ────────────────────────────────────────────
    def _typo_neighbours(self, word):
        """
        If `word` looks misspelled, return {vocab word: document frequency}
        for the words one edit away; otherwise return an empty dict.
        """
        own_df = self.df.get(word, 0)
        if own_df > self.TYPO_MAX_DF or len(word) < self.TYPO_MIN_LEN:
            return {}
        if word not in self._typo_cache:
            near = {v: self.df[v] for v in self.vocab_list
                    if abs(len(v) - len(word)) <= 1 and v != word
                    and self._levenshtein(word, v) <= 1}
            if near and max(near.values()) < self.TYPO_DF_RATIO * own_df:
                near = {}       # rare but probably genuine (e.g. a surname)
            self._typo_cache[word] = near
        return self._typo_cache[word]

    # ── Spell correction (frequency-weighted) ─────────────────────
    def spell_correct(self, word, max_dist=2):
        """Return closest vocabulary word (preferring common words), or None."""
        word = word.lower()
        if word in self.vocab:
            # Usually correct, unless it is a misspelling within the catalog
            near = self._typo_neighbours(word)
            return max(near, key=near.get) if near else None

        # Use difflib for fast, high-quality candidates (cutoff=0.6)
        candidates = difflib.get_close_matches(word, self.vocab_list, n=10, cutoff=0.6)
        if not candidates:
            return None

        # Pick the candidate with the lowest edit distance;
        # break ties by choosing the most frequent token
        best, best_d, best_freq = None, max_dist + 1, -1
        for c in candidates:
            d = self._levenshtein(word, c)
            freq = self.token_freq.get(c, 0)
            if d < best_d or (d == best_d and freq > best_freq):
                best, best_d, best_freq = c, d, freq

        return best if best_d <= max_dist else None

    def suggest_query(self, query):
        """Try to correct each word in the query; return corrected query or None."""
        tokens = query.lower().split()
        corrected = []
        changed = False
        for tok in tokens:
            if tok in _STOP or len(tok) <= 2:
                corrected.append(tok)
                continue
            fix = self.spell_correct(tok)
            if fix:
                corrected.append(fix)
                changed = True
            else:
                corrected.append(tok)
        return ' '.join(corrected) if changed else None

    # ── BM25 Keyword search ───────────────────────────────────────
    def search(self, query, max_results=50):
        """
        Okapi BM25 scoring with field-weighted boosting.

        BM25(q, D) = Σ IDF(qi) × (tf_boosted × (k1+1)) /
                      (tf_boosted + k1 × (1 - b + b × |D|/avgdl))

        Field boosts: title=2.0×, author=1.5×, other=1.0×
        Fuzzy: misspelled words also match their Levenshtein ≤ 1 neighbours,
        weighted by how common each neighbour is.
        """
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        # Score every document containing a query word (or, for misspelled
        # words, a neighbour). A document's score for one query word is that
        # of its best-matching variant.
        totals = defaultdict(float)
        for qt in query_tokens:
            variants = {qt: 1.0}
            idf_val = None
            near = self._typo_neighbours(qt)
            if near:
                # Use the likely intended word's IDF for all variants, so rare
                # misspellings don't outrank it
                best = max(near, key=near.get)
                idf_val = self.idf[best]
                variants.update({v: n / near[best] for v, n in near.items()})

            term_scores = {}
            for term, weight in variants.items():
                for rid in self.inv_idx.get(term, ()):
                    sc = weight * self._bm25_term_score(term, rid, idf_val)
                    if sc > term_scores.get(rid, 0.0):
                        term_scores[rid] = sc
            for rid, sc in term_scores.items():
                totals[rid] += sc

        if not totals:
            return []

        scores = list(totals.items())
        scores.sort(key=lambda x: (-x[1], x[0]))
        # Normalize scores to [0, 1] and attach to records
        max_score = scores[0][1] if scores else 1.0
        results = []
        for rid, sc in scores[:max_results]:
            rec = dict(self.records[rid])
            rec['_score'] = sc / max_score if max_score > 0 else 0.0
            rec['_raw_score'] = sc
            results.append(rec)
        return results

    # ── Author search ─────────────────────────────────────────────
    def search_author(self, name, max_results=50):
        tokens = _tokenize(name)
        if not tokens:
            return []

        results = []
        for rec in self.records:
            if not rec['author']:
                continue
            at = self.author_tokens[rec['id']]
            matched = sum(1 for t in tokens if t in at)
            if matched == len(tokens):
                results.append(rec)
            elif matched > 0 and matched >= len(tokens) - 1:
                # Allow 1 missing token for fuzzy
                results.append(rec)
            if len(results) >= max_results:
                break
        return results

    # ── ISBN search ───────────────────────────────────────────────
    def search_isbn(self, isbn):
        clean = re.sub(r'[\s\-]', '', isbn).lower()
        for rec in self.records:
            if rec['isbn'] and re.sub(r'[\s\-]', '', rec['isbn']).lower() == clean:
                return [rec]
        return []

    # ── Filter helpers ────────────────────────────────────────────
    def filter_type(self, type_name, source=None):
        q = type_name.lower()
        pool = source if source is not None else self.records
        return [r for r in pool if r.get('type') and r['type'].lower() == q]

    def filter_publisher(self, pub_name, source=None):
        q = pub_name.lower()
        pool = source if source is not None else self.records
        return [r for r in pool if r.get('publisher') and q in r['publisher'].lower()]

    def filter_place(self, place_name, source=None):
        q = place_name.lower()
        pool = source if source is not None else self.records
        return [r for r in pool if r.get('place') and q in r['place'].lower()]


# ══════════════════════════════════════════════════════════════════
#  3.  TF-IDF RECOMMENDATION ENGINE
# ══════════════════════════════════════════════════════════════════

class RecommendationEngine:
    """TF-IDF cosine similarity on book summaries."""

    def __init__(self, records):
        t0 = time.time()
        self.rec_ids = []         # indices into `records` for books that have summaries
        self.records = records
        texts = []

        for rec in records:
            if rec.get('summary'):
                self.rec_ids.append(rec['id'])
                texts.append(rec['summary'])

        self.ready = len(texts) >= 2
        if not self.ready:
            print(f'{Fore.YELLOW}Recommendations: need ≥2 summaries (have {len(texts)}){Style.RESET_ALL}')
            return

        print(f'{Fore.CYAN}Building TF-IDF matrix on {len(texts)} summaries …{Style.RESET_ALL}', end=' ', flush=True)
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)

        # Map record id → index in tfidf_matrix
        self.id_to_tfidf_idx = {rid: i for i, rid in enumerate(self.rec_ids)}
        elapsed = time.time() - t0
        print(f'{Fore.GREEN}done{Style.RESET_ALL} [{elapsed:.1f}s]')

    def recommend(self, title, top_k=5):
        """Find books with most similar summaries to the given title."""
        if not self.ready:
            return None, 'Recommendation engine has too few summaries to work with.'

        # Find the book by title (normalize punctuation for matching)
        def _norm(s):
            return re.sub(r'[^a-z0-9\s]', '', s.lower()).strip()

        title_norm = _norm(title)
        target_id = None
        target_id_partial = None
        for rec in self.records:
            rec_norm = _norm(rec['title'])
            if rec_norm == title_norm:
                # Prefer version that HAS a summary
                if rec['id'] in self.id_to_tfidf_idx:
                    target_id = rec['id']
                    break
                if target_id is None:
                    target_id = rec['id']
            elif title_norm in rec_norm or rec_norm in title_norm:
                if target_id_partial is None:
                    target_id_partial = rec['id']
                # Prefer version with summary
                if rec['id'] in self.id_to_tfidf_idx:
                    target_id_partial = rec['id']

        if target_id is None:
            target_id = target_id_partial

        if target_id is None:
            return None, f'Could not find a book titled "{title}".'

        if target_id not in self.id_to_tfidf_idx:
            return None, f'The book "{self.records[target_id]["title"]}" has no summary -- cannot compute similarity.'

        idx = self.id_to_tfidf_idx[target_id]
        sims = cosine_similarity(self.tfidf_matrix[idx:idx+1], self.tfidf_matrix)[0]

        # Get top-k, excluding itself
        ranked = np.argsort(sims)[::-1]
        results = []
        for r in ranked:
            if self.rec_ids[r] == target_id:
                continue
            rec = self.records[self.rec_ids[r]]
            rec_copy = dict(rec)
            rec_copy['_similarity'] = float(sims[r])
            results.append(rec_copy)
            if len(results) >= top_k:
                break

        return results, None


# ══════════════════════════════════════════════════════════════════
#  3b. SEMANTIC RECOMMENDATION ENGINE (Sentence Embeddings)
# ══════════════════════════════════════════════════════════════════

class SemanticRecommender:
    """
    Content-based recommendation using sentence embeddings.

    Encodes ALL book titles (+ author + type) into dense vectors using
    a pre-trained sentence transformer. For any user query, finds the
    books whose embeddings are closest by cosine similarity.

    This gives SEMANTIC understanding:
        "vector space" → recommends "Linear Algebra"
        "neural networks" → recommends "Deep Learning", "Machine Learning"
        "water pollution" → recommends "Environmental Engineering"
    """

    MODEL_NAME = 'all-MiniLM-L6-v2'   # 80 MB, 384-dim, fast on CPU

    def __init__(self, records, cache_path=None):
        self.records = records
        self.ready = False
        self.model = None
        self.embeddings = None

        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.cache_path = cache_path or os.path.join(base_dir, 'embeddings_cache.npy')

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            print(f'{Fore.YELLOW}SemanticRecommender: sentence-transformers not installed. '
                  f'Run: pip install sentence-transformers{Style.RESET_ALL}')
            return

        print(f'{Fore.CYAN}Loading semantic model ({self.MODEL_NAME}) ...{Style.RESET_ALL}',
              end=' ', flush=True)
        t0 = time.time()
        self.model = SentenceTransformer(self.MODEL_NAME)

        # Build text representation for each record
        self.texts = []
        for r in records:
            parts = [r['title']]
            if r.get('author'):
                parts.append(f"by {r['author']}")
            if r.get('type'):
                parts.append(f"[{r['type']}]")
            if r.get('summary'):
                parts.append(r['summary'][:200])
            self.texts.append(' '.join(parts))

        # Try to load cached embeddings
        if os.path.exists(self.cache_path):
            try:
                cached = np.load(self.cache_path)
                if cached.shape[0] == len(self.texts):
                    self.embeddings = cached
                    elapsed = time.time() - t0
                    print(f'{Fore.GREEN}loaded from cache{Style.RESET_ALL} '
                          f'[{len(self.texts):,} books, {elapsed:.1f}s]')
                    self.ready = True
                    return
            except Exception:
                pass  # Re-encode if cache is invalid

        # Encode all titles (batch processing)
        print(f'encoding {len(self.texts):,} books ...', end=' ', flush=True)
        self.embeddings = self.model.encode(
            self.texts,
            show_progress_bar=True,
            batch_size=256,
            normalize_embeddings=True,   # Pre-normalize for fast cosine sim
        )

        # Cache to disk
        try:
            np.save(self.cache_path, self.embeddings)
        except Exception:
            pass

        elapsed = time.time() - t0
        print(f'{Fore.GREEN}done{Style.RESET_ALL} [{elapsed:.1f}s]')
        self.ready = True

    def recommend_by_query(self, query, top_k=10):
        """
        Given a user query (topic, concept, interest), find the most
        semantically relevant books.

        Args:
            query: User's text query (e.g., "vector space", "neural networks")
            top_k: Number of recommendations to return.

        Returns:
            (results, error_message) tuple.
        """
        if not self.ready:
            return None, 'Semantic recommender is not available.'

        # Encode the query
        query_vec = self.model.encode([query], normalize_embeddings=True)

        # Cosine similarity (since embeddings are normalized, dot product = cosine)
        sims = (self.embeddings @ query_vec.T).flatten()

        # Get top-k
        top_indices = np.argsort(sims)[::-1][:top_k]

        results = []
        for idx in top_indices:
            rec = dict(self.records[idx])
            rec['_similarity'] = float(sims[idx])
            results.append(rec)

        return results, None

    def recommend_by_book(self, book_index, top_k=10):
        """
        Given a book (by index), find the most similar books.

        This works for ALL 156K books, not just ones with summaries.
        """
        if not self.ready:
            return None, 'Semantic recommender is not available.'

        book_vec = self.embeddings[book_index:book_index+1]
        sims = (self.embeddings @ book_vec.T).flatten()

        top_indices = np.argsort(sims)[::-1]
        results = []
        for idx in top_indices:
            if idx == book_index:
                continue
            rec = dict(self.records[idx])
            rec['_similarity'] = float(sims[idx])
            results.append(rec)
            if len(results) >= top_k:
                break

        return results, None


# ══════════════════════════════════════════════════════════════════
#  3c. USER PROFILE & PERSONA-BASED RECOMMENDATION
# ══════════════════════════════════════════════════════════════════

class UserProfile:
    """
    Session-based user profile that tracks behavior for personalized
    recommendations (Netflix/Flipkart style).

    Tracks:
      - Query history with timestamps (for recency weighting)
      - Query embeddings (for interest vector computation)
      - Viewed book IDs (for deduplication)
      - Interest categories (auto-inferred from queries)

    The profile builds a dynamic "interest vector" by aggregating all
    query embeddings with exponential recency decay — recent searches
    matter more than old ones.
    """

    # Decay half-life in number of queries (after 5 queries, weight = 0.5)
    DECAY_HALF_LIFE = 5

    def __init__(self):
        self.reset()

    def reset(self):
        """Clear all profile data (new session)."""
        self.queries = []           # list of query strings
        self.query_embeddings = []  # list of numpy arrays (384-dim)
        self.query_times = []       # timestamps for each query
        self.seen_book_ids = set()  # IDs of books shown to user
        self.interest_tags = []     # inferred topic labels
        self.interaction_count = 0

    def add_query(self, query, embedding=None):
        """Record a user query and its embedding."""
        self.queries.append(query)
        self.query_times.append(time.time())
        self.interaction_count += 1

        if embedding is not None:
            self.query_embeddings.append(embedding)

        # Auto-tag interests from query keywords
        self._update_interest_tags(query)

    def add_seen_books(self, results):
        """Mark books as already shown to the user."""
        for rec in results:
            self.seen_book_ids.add(rec.get('id', -1))

    def get_interest_vector(self):
        """
        Compute the user's aggregate interest vector using exponential
        recency-weighted averaging.

        Recent queries get higher weight:
            weight_i = 2^(-(n - i) / half_life)

        where n is the total number of queries and i is the query index.
        """
        if not self.query_embeddings:
            return None

        n = len(self.query_embeddings)
        weights = []
        for i in range(n):
            # Exponential decay: more recent = higher weight
            age = n - 1 - i   # 0 for most recent, n-1 for oldest
            w = 2.0 ** (-age / self.DECAY_HALF_LIFE)
            weights.append(w)

        # Weighted average of embeddings
        weights = np.array(weights, dtype=np.float32)
        weights /= weights.sum()

        embeddings = np.stack(self.query_embeddings)
        interest_vec = (embeddings.T @ weights).flatten()

        # Normalize to unit length
        norm = np.linalg.norm(interest_vec)
        if norm > 0:
            interest_vec /= norm

        return interest_vec

    def _update_interest_tags(self, query):
        """Extract topic-level tags from query for display."""
        tokens = _tokenize(query)
        for tok in tokens:
            if tok not in self.interest_tags and len(tok) >= 3:
                self.interest_tags.append(tok)
        # Keep only the last 20 unique tags
        self.interest_tags = self.interest_tags[-20:]

    def get_summary(self):
        """Return a human-readable summary of the user profile."""
        if not self.queries:
            return "No activity yet. Search for some books first!"

        lines = []
        lines.append(f"Searches: {len(self.queries)}")
        lines.append(f"Books seen: {len(self.seen_book_ids)}")
        if self.interest_tags:
            lines.append(f"Interests: {', '.join(self.interest_tags[-10:])}")
        if self.queries:
            lines.append(f"Recent: {', '.join(self.queries[-5:])}")
        return '\n'.join(lines)

    @property
    def has_profile(self):
        """True if the user has enough data for persona recommendations."""
        return len(self.query_embeddings) >= 1


class PersonaRecommender:
    """
    Netflix/Flipkart-style session-based recommendation engine.

    Uses the UserProfile's aggregated interest vector to find books
    the user would enjoy, filtering out books they've already seen.

    Algorithm:
      1. Get user's interest vector (recency-weighted average of query embeddings)
      2. Compute cosine similarity against all 156K book embeddings
      3. Exclude books the user has already seen in this session
      4. Return top-K recommendations with similarity scores

    This is the same core algorithm used by Netflix (user embedding ≈
    average of rated movie embeddings) and Spotify (playlist embedding ≈
    average of listened track embeddings).
    """

    def __init__(self, semantic_recommender):
        self.sem = semantic_recommender
        self.ready = (self.sem is not None and self.sem.ready)

    def recommend(self, user_profile, top_k=20):
        """
        Generate personalized recommendations based on user's session behavior.

        Args:
            user_profile: UserProfile instance with accumulated queries
            top_k: Number of recommendations to return

        Returns:
            (results, error_message) tuple
        """
        if not self.ready:
            return None, "Semantic recommender not available."

        if not user_profile.has_profile:
            return None, ("I need to learn your interests first! "
                         "Search for a few topics, then ask me again.")

        # Get the user's aggregated interest vector
        interest_vec = user_profile.get_interest_vector()
        if interest_vec is None:
            return None, "Not enough data to build your profile."

        # Compute similarity against all books
        sims = (self.sem.embeddings @ interest_vec.reshape(-1, 1)).flatten()

        # Sort by similarity
        top_indices = np.argsort(sims)[::-1]

        # Build results, excluding already-seen books
        results = []
        for idx in top_indices:
            rid = self.sem.records[idx].get('id', idx)
            if rid in user_profile.seen_book_ids:
                continue

            rec = dict(self.sem.records[idx])
            rec['_similarity'] = float(sims[idx])
            rec['_score'] = float(sims[idx])
            results.append(rec)

            if len(results) >= top_k:
                break

        # Normalize scores
        if results:
            max_sim = results[0]['_similarity']
            for rec in results:
                rec['_score'] = rec['_similarity'] / max_sim if max_sim > 0 else 0.0

        return results, None

    def recommend_by_category(self, user_profile, category, top_k=20):
        """
        Recommend books combining user profile with a specific category.

        Blends the user's general interest vector (70%) with the
        category query vector (30%) for targeted discovery.
        """
        if not self.ready or not user_profile.has_profile:
            return None, "Need more search history."

        interest_vec = user_profile.get_interest_vector()
        cat_vec = self.sem.model.encode([category], normalize_embeddings=True)[0]

        # Blend: 70% user taste + 30% category
        blended = 0.7 * interest_vec + 0.3 * cat_vec
        norm = np.linalg.norm(blended)
        if norm > 0:
            blended /= norm

        sims = (self.sem.embeddings @ blended.reshape(-1, 1)).flatten()
        top_indices = np.argsort(sims)[::-1]

        results = []
        for idx in top_indices:
            rid = self.sem.records[idx].get('id', idx)
            if rid in user_profile.seen_book_ids:
                continue
            rec = dict(self.sem.records[idx])
            rec['_similarity'] = float(sims[idx])
            rec['_score'] = float(sims[idx])
            results.append(rec)
            if len(results) >= top_k:
                break

        if results:
            max_sim = results[0]['_similarity']
            for rec in results:
                rec['_score'] = rec['_similarity'] / max_sim if max_sim > 0 else 0.0

        return results, None


# ══════════════════════════════════════════════════════════════════
#  3d. QUERY EXPANSION (Embedding-based)
# ══════════════════════════════════════════════════════════════════

class QueryExpander:
    """
    Expands user queries with semantically related terms using embeddings.

    Uses the bi-encoder to find vocabulary terms that are close in embedding
    space to the query. This improves recall by including alternative
    terminology (e.g., "neural networks" → adds "deep learning").
    """

    def __init__(self, semantic_recommender, search_index):
        self.sem = semantic_recommender
        self.idx = search_index
        self.ready = (self.sem is not None and self.sem.ready)

        if self.ready:
            self._build_vocab_embeddings()

    def _build_vocab_embeddings(self):
        """Encode the top vocabulary terms for expansion matching."""
        # Only use frequent, meaningful terms (top 5000 by frequency)
        sorted_vocab = sorted(self.idx.token_freq.items(), key=lambda x: -x[1])
        self.expansion_vocab = [w for w, _ in sorted_vocab[:5000]
                                if len(w) >= 3]
        if self.expansion_vocab and self.sem.model:
            self.vocab_embeddings = self.sem.model.encode(
                self.expansion_vocab,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=256,
            )
        else:
            self.ready = False

    def expand(self, query, n_terms=3, min_similarity=0.3):
        """
        Expand query with n_terms semantically related vocabulary words.

        Args:
            query: Original user query
            n_terms: Number of expansion terms to add
            min_similarity: Minimum cosine similarity threshold

        Returns:
            Expanded query string
        """
        if not self.ready:
            return query

        query_tokens = set(_tokenize(query))
        if not query_tokens:
            return query

        # Encode query
        q_vec = self.sem.model.encode([query], normalize_embeddings=True)

        # Compute similarities against vocabulary
        sims = (self.vocab_embeddings @ q_vec.T).flatten()

        # Get top terms that aren't already in the query
        top_indices = np.argsort(sims)[::-1]
        added = []
        for i in top_indices:
            term = self.expansion_vocab[i]
            if term not in query_tokens and sims[i] >= min_similarity:
                added.append(term)
                if len(added) >= n_terms:
                    break

        if added:
            return query + ' ' + ' '.join(added)
        return query


# ══════════════════════════════════════════════════════════════════
#  3d. HYBRID RETRIEVER (BM25 + Dense Embeddings + RRF)
# ══════════════════════════════════════════════════════════════════

class HybridRetriever:
    """
    Multi-stage hybrid retrieval combining sparse (BM25) and dense
    (sentence embeddings) retrieval using Reciprocal Rank Fusion.

    Pipeline:
        Stage 1a: BM25 search → top-K ranked list
        Stage 1b: Dense embedding search → top-K ranked list
        Fusion:   Reciprocal Rank Fusion (RRF) merges both lists
        Stage 2:  Cross-encoder re-ranking (optional)

    RRF Formula:
        RRF_score(d) = Σ 1 / (k + rank_i(d))
        where k=60 (standard) and rank_i is the position in each list.
    """

    RRF_K = 60   # RRF smoothing constant (standard value from the paper)

    def __init__(self, search_index, semantic_recommender,
                 cross_encoder_reranker=None, query_expander=None):
        self.idx = search_index
        self.sem = semantic_recommender
        self.reranker = cross_encoder_reranker
        self.expander = query_expander

        self.bm25_available = True
        self.dense_available = (self.sem is not None and self.sem.ready)

        mode_parts = ['BM25']
        if self.dense_available:
            mode_parts.append('Dense')
        if self.reranker and self.reranker.ready:
            mode_parts.append('CrossEncoder')
        if self.expander and self.expander.ready:
            mode_parts.append('QE')

        self.mode = ' + '.join(mode_parts)
        print(f'{Fore.CYAN}HybridRetriever:{Style.RESET_ALL} {Fore.GREEN}{self.mode}{Style.RESET_ALL}')

    def _rrf_fuse(self, bm25_results, dense_results, top_k=50):
        """
        Reciprocal Rank Fusion of two ranked lists.

        RRF_score(d) = Σ 1 / (k + rank_i(d))

        Returns merged list sorted by RRF score, each result annotated with
        _bm25_rank, _dense_rank, _rrf_score.
        """
        k = self.RRF_K

        # Build rank maps: record_id → rank (1-based)
        bm25_rank = {}
        for rank, rec in enumerate(bm25_results, 1):
            bm25_rank[rec['id']] = rank

        dense_rank = {}
        for rank, rec in enumerate(dense_results, 1):
            dense_rank[rec['id']] = rank

        # Collect all candidate document IDs
        all_ids = set(bm25_rank.keys()) | set(dense_rank.keys())

        # Compute RRF score for each candidate
        scored = []
        for doc_id in all_ids:
            rrf_score = 0.0
            br = bm25_rank.get(doc_id, None)
            dr = dense_rank.get(doc_id, None)

            if br is not None:
                rrf_score += 1.0 / (k + br)
            if dr is not None:
                rrf_score += 1.0 / (k + dr)

            scored.append((doc_id, rrf_score, br, dr))

        # Sort by RRF score descending
        scored.sort(key=lambda x: -x[1])

        # Build result list
        # Create a lookup of records by ID from both lists
        rec_map = {}
        for rec in bm25_results:
            rec_map[rec['id']] = rec
        for rec in dense_results:
            if rec['id'] not in rec_map:
                rec_map[rec['id']] = rec

        results = []
        for doc_id, rrf_score, br, dr in scored[:top_k]:
            rec = dict(rec_map[doc_id])
            rec['_rrf_score'] = rrf_score
            rec['_bm25_rank'] = br
            rec['_dense_rank'] = dr
            # Normalize RRF score to [0, 1] for display
            rec['_score'] = rrf_score
            results.append(rec)

        # Normalize scores
        if results:
            max_rrf = results[0]['_rrf_score']
            for rec in results:
                rec['_score'] = rec['_rrf_score'] / max_rrf if max_rrf > 0 else 0.0

        return results

    def search(self, query, max_results=50, use_expansion=True,
               use_reranking=True, bm25_weight=1.0, dense_weight=1.0):
        """
        Full hybrid retrieval pipeline.

        Args:
            query: User's search query
            max_results: Max number of results to return
            use_expansion: Whether to expand query before search
            use_reranking: Whether to apply cross-encoder re-ranking
            bm25_weight: Weight for BM25 results (unused in RRF, reserved)
            dense_weight: Weight for dense results (unused in RRF, reserved)

        Returns:
            List of result dicts with RRF scores.
        """
        # Optional: expand query
        expanded_query = query
        if use_expansion and self.expander and self.expander.ready:
            expanded_query = self.expander.expand(query, n_terms=3)

        # Stage 1a: BM25 search (with expanded query)
        bm25_results = self.idx.search(expanded_query, max_results=max_results)

        # Stage 1b: Dense embedding search (with original query for precision)
        dense_results = []
        if self.dense_available:
            dense_results, _ = self.sem.recommend_by_query(query, top_k=max_results)
            dense_results = dense_results or []

        # Fusion
        if bm25_results and dense_results:
            results = self._rrf_fuse(bm25_results, dense_results, top_k=max_results)
        elif bm25_results:
            results = bm25_results
        elif dense_results:
            results = dense_results
        else:
            return []

        # Stage 2: Cross-encoder re-ranking (top 30)
        if (use_reranking and self.reranker and self.reranker.ready
                and len(results) > 1):
            results = self.reranker.rerank(query, results, top_k=min(30, len(results)))

        return results[:max_results]

    def search_bm25_only(self, query, max_results=50):
        """BM25 search only (for ablation study)."""
        return self.idx.search(query, max_results=max_results)

    def search_dense_only(self, query, max_results=50):
        """Dense embedding search only (for ablation study)."""
        if not self.dense_available:
            return []
        results, _ = self.sem.recommend_by_query(query, top_k=max_results)
        return results or []

    def search_hybrid_no_rerank(self, query, max_results=50, use_expansion=True):
        """Hybrid search without cross-encoder (for ablation study)."""
        return self.search(query, max_results=max_results,
                          use_expansion=use_expansion, use_reranking=False)


# ══════════════════════════════════════════════════════════════════
#  3e. CROSS-ENCODER RE-RANKER (Stage 2)
# ══════════════════════════════════════════════════════════════════

class CrossEncoderReranker:
    """
    Stage-2 re-ranker using a cross-encoder model.

    Cross-encoders read (query, document) TOGETHER through all transformer
    layers, enabling full attention. This is much more accurate than
    bi-encoders but too slow for initial retrieval on 156K documents.

    Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (~80 MB, optimized for search)
    """

    MODEL_NAME = 'cross-encoder/ms-marco-MiniLM-L-6-v2'

    def __init__(self):
        self.model = None
        self.ready = False

        try:
            from sentence_transformers import CrossEncoder
            print(f'{Fore.CYAN}Loading cross-encoder ({self.MODEL_NAME}) ...{Style.RESET_ALL}',
                  end=' ', flush=True)
            t0 = time.time()
            self.model = CrossEncoder(self.MODEL_NAME)
            elapsed = time.time() - t0
            print(f'{Fore.GREEN}done{Style.RESET_ALL} [{elapsed:.1f}s]')
            self.ready = True
        except ImportError:
            print(f'{Fore.YELLOW}CrossEncoder: sentence-transformers not installed.{Style.RESET_ALL}')
        except Exception as e:
            print(f'{Fore.YELLOW}CrossEncoder: failed to load: {e}{Style.RESET_ALL}')

    def rerank(self, query, results, top_k=30):
        """
        Re-rank results using the cross-encoder.

        Args:
            query: User's search query
            results: List of result dicts from Stage 1
            top_k: Number of results to re-rank and return

        Returns:
            Re-ranked list of result dicts with _ce_score field.
        """
        if not self.ready or not results:
            return results

        # Only re-rank the top candidates (cross-encoder is slow)
        candidates = results[:top_k]

        # Build (query, document_text) pairs
        pairs = []
        for rec in candidates:
            doc_text = rec.get('title', '')
            if rec.get('author'):
                doc_text += f" by {rec['author']}"
            if rec.get('type'):
                doc_text += f" [{rec['type']}]"
            pairs.append([query, doc_text])

        # Score all pairs
        scores = self.model.predict(pairs)

        # Attach scores and re-sort
        for rec, score in zip(candidates, scores):
            rec['_ce_score'] = float(score)

        candidates.sort(key=lambda x: -x['_ce_score'])

        # Normalize cross-encoder scores to [0, 1]
        if candidates:
            max_ce = max(r['_ce_score'] for r in candidates)
            min_ce = min(r['_ce_score'] for r in candidates)
            range_ce = max_ce - min_ce if max_ce != min_ce else 1.0
            for rec in candidates:
                rec['_score'] = (rec['_ce_score'] - min_ce) / range_ce

        return candidates


# ══════════════════════════════════════════════════════════════════
#  4.  RETRIEVAL EVALUATION (IR Metrics)
# ══════════════════════════════════════════════════════════════════

# Benchmark: queries with known-relevant titles (substring match on title)
# These are designed so we KNOW which books should appear in results.
BENCHMARK_QUERIES = [
    {
        'query': 'machine learning',
        'relevant_keywords': ['machine learning'],
        'description': 'Books about machine learning',
    },
    {
        'query': 'data structures',
        'relevant_keywords': ['data structure'],
        'description': 'Books about data structures',
    },
    {
        'query': 'thermodynamics',
        'relevant_keywords': ['thermodynamic'],
        'description': 'Books about thermodynamics',
    },
    {
        'query': 'linear algebra',
        'relevant_keywords': ['linear algebra'],
        'description': 'Books about linear algebra',
    },
    {
        'query': 'computer networks',
        'relevant_keywords': ['computer network'],
        'description': 'Books about computer networks',
    },
    {
        'query': 'organic chemistry',
        'relevant_keywords': ['organic chemistry'],
        'description': 'Books about organic chemistry',
    },
    {
        'query': 'signal processing',
        'relevant_keywords': ['signal processing'],
        'description': 'Books about signal processing',
    },
    {
        'query': 'artificial intelligence',
        'relevant_keywords': ['artificial intelligence'],
        'description': 'Books about AI',
    },
    {
        'query': 'quantum mechanics',
        'relevant_keywords': ['quantum mechanic'],
        'description': 'Books about quantum mechanics',
    },
    {
        'query': 'fluid mechanics',
        'relevant_keywords': ['fluid mechanic'],
        'description': 'Books about fluid mechanics',
    },
    {
        'query': 'operating systems',
        'relevant_keywords': ['operating system'],
        'description': 'Books about operating systems',
    },
    {
        'query': 'probability and statistics',
        'relevant_keywords': ['probability', 'statistics'],
        'description': 'Books about probability/statistics',
    },
    {
        'query': 'digital electronics',
        'relevant_keywords': ['digital electronic'],
        'description': 'Books about digital electronics',
    },
    {
        'query': 'control systems',
        'relevant_keywords': ['control system'],
        'description': 'Books about control systems',
    },
    {
        'query': 'finite element',
        'relevant_keywords': ['finite element'],
        'description': 'Books about FEM',
    },
]


class RetrievalEvaluator:
    """Evaluates retrieval quality using standard IR metrics."""

    def __init__(self, search_index, records):
        self.search_index = search_index
        self.records = records

    def _is_relevant(self, record, keywords):
        """Check if a record is relevant based on keyword presence in title."""
        title = record.get('title', '').lower()
        return any(kw.lower() in title for kw in keywords)

    def _count_total_relevant(self, keywords):
        """Count total relevant documents in the full catalog."""
        return sum(1 for r in self.records
                   if any(kw.lower() in r.get('title', '').lower() for kw in keywords))

    # ── Core IR Metrics ───────────────────────────────────────────

    @staticmethod
    def precision_at_k(relevance_list, k):
        """Fraction of top-k results that are relevant."""
        top_k = relevance_list[:k]
        if not top_k:
            return 0.0
        return sum(top_k) / len(top_k)

    @staticmethod
    def recall_at_k(relevance_list, k, total_relevant):
        """Fraction of all relevant docs found in top-k."""
        if total_relevant == 0:
            return 0.0
        return sum(relevance_list[:k]) / total_relevant

    @staticmethod
    def reciprocal_rank(relevance_list):
        """1 / rank of the first relevant result."""
        for i, rel in enumerate(relevance_list):
            if rel:
                return 1.0 / (i + 1)
        return 0.0

    @staticmethod
    def average_precision(relevance_list, total_relevant):
        """Average of precision@k for each relevant result position."""
        if total_relevant == 0:
            return 0.0
        cumsum = 0
        ap = 0.0
        for i, rel in enumerate(relevance_list):
            if rel:
                cumsum += 1
                ap += cumsum / (i + 1)
        return ap / total_relevant

    @staticmethod
    def ndcg_at_k(relevance_list, k):
        """Normalized Discounted Cumulative Gain at k."""
        def dcg(rels):
            return sum(r / math.log2(i + 2) for i, r in enumerate(rels))

        actual = dcg(relevance_list[:k])
        ideal = dcg(sorted(relevance_list[:k], reverse=True))
        # For binary relevance, ideal = dcg of [1,1,...,1,0,0,...]
        n_rel = sum(relevance_list[:k])
        ideal = dcg([1] * n_rel + [0] * (k - n_rel))
        return actual / ideal if ideal > 0 else 0.0

    # ── Run full benchmark ────────────────────────────────────────

    def run_benchmark(self, k_values=(5, 10, 20)):
        """Run all benchmark queries and print detailed IR metrics."""
        max_k = max(k_values)

        print(f'\n  {Fore.CYAN}{Style.BRIGHT}'
              f'======== RETRIEVAL EVALUATION BENCHMARK ========{Style.RESET_ALL}')
        print(f'  Queries: {len(BENCHMARK_QUERIES)}  |  K values: {list(k_values)}')
        print(f'  Catalog: {len(self.records):,} records')
        print()

        # Accumulators for macro averages
        all_metrics = {k: {'p': [], 'r': [], 'ndcg': []} for k in k_values}
        all_mrr = []
        all_ap = []

        # ── Per-query results ─────────────────────────────────────
        for qi, bench in enumerate(BENCHMARK_QUERIES):
            query = bench['query']
            keywords = bench['relevant_keywords']
            desc = bench['description']

            # Run search
            results = self.search_index.search(query, max_results=max_k)

            # Build binary relevance vector
            rel_vec = [1 if self._is_relevant(r, keywords) else 0 for r in results]
            total_rel = self._count_total_relevant(keywords)

            # Compute metrics
            rr = self.reciprocal_rank(rel_vec)
            ap = self.average_precision(rel_vec, total_rel)
            all_mrr.append(rr)
            all_ap.append(ap)

            # Print query header
            rel_found = sum(rel_vec)
            print(f'  {Fore.YELLOW}Q{qi+1}: "{query}"{Style.RESET_ALL}  '
                  f'({desc})  '
                  f'[{rel_found}/{len(results)} relevant in top-{max_k}, '
                  f'{total_rel} total in catalog]')

            # Print per-K metrics
            row_parts = []
            for k in k_values:
                p = self.precision_at_k(rel_vec, k)
                r = self.recall_at_k(rel_vec, k, total_rel)
                n = self.ndcg_at_k(rel_vec, k)
                all_metrics[k]['p'].append(p)
                all_metrics[k]['r'].append(r)
                all_metrics[k]['ndcg'].append(n)
                row_parts.append(f'P@{k}={p:.2f}  R@{k}={r:.2f}  NDCG@{k}={n:.2f}')

            print(f'    {Fore.WHITE}' + '  |  '.join(row_parts) + Style.RESET_ALL)
            print(f'    RR={rr:.2f}  AP={ap:.2f}')
            print()

        # ── Macro Averages ────────────────────────────────────────
        n_queries = len(BENCHMARK_QUERIES)
        print(f'  {Fore.CYAN}{Style.BRIGHT}'
              f'=============== AGGREGATE SCORES ==============={Style.RESET_ALL}')
        print()

        # Table header
        header = f'  {"Metric":20s}'
        for k in k_values:
            header += f'  {"@" + str(k):>8s}'
        print(f'  {Fore.WHITE}{Style.BRIGHT}{header}{Style.RESET_ALL}')
        print(f'  ' + '-' * (22 + 10 * len(k_values)))

        # Precision row
        row = f'  {"Precision":20s}'
        for k in k_values:
            val = sum(all_metrics[k]['p']) / n_queries
            row += f'  {val:8.3f}'
        print(f'  {Fore.GREEN}{row}{Style.RESET_ALL}')

        # Recall row
        row = f'  {"Recall":20s}'
        for k in k_values:
            val = sum(all_metrics[k]['r']) / n_queries
            row += f'  {val:8.3f}'
        print(f'  {Fore.GREEN}{row}{Style.RESET_ALL}')

        # NDCG row
        row = f'  {"NDCG":20s}'
        for k in k_values:
            val = sum(all_metrics[k]['ndcg']) / n_queries
            row += f'  {val:8.3f}'
        print(f'  {Fore.GREEN}{row}{Style.RESET_ALL}')

        # MRR and MAP (single values)
        mrr = sum(all_mrr) / n_queries
        map_score = sum(all_ap) / n_queries
        print()
        print(f'  {Fore.GREEN}{"MRR":20s}  {mrr:8.3f}{Style.RESET_ALL}')
        print(f'  {Fore.GREEN}{"MAP":20s}  {map_score:8.3f}{Style.RESET_ALL}')

        print(f'\n  {Fore.CYAN}' + '=' * 48 + Style.RESET_ALL)
        print(f'  MRR  = Mean Reciprocal Rank (how early is the 1st relevant result?)')
        print(f'  MAP  = Mean Average Precision (overall ranking quality)')
        print(f'  NDCG = Normalized Discounted Cumulative Gain (position-weighted relevance)')
        print()


# ══════════════════════════════════════════════════════════════════
#  5.  INTENT CLASSIFIER
# ══════════════════════════════════════════════════════════════════

INTENT_RULES = [
    # ─── Conversation control ────────────────────────────────────
    ('QUIT',     [re.compile(r'^\s*(quit|exit|bye|goodbye|close)\s*$', re.I)]),
    ('GREETING', [re.compile(r'^\s*(hi|hello|hey|namaste|greetings)\s*$', re.I)]),
    ('HELP',     [re.compile(r'^\s*(help|commands|what can you do|features|how to use|\?)\s*$', re.I)]),
    ('EVALUATE', [re.compile(r'^\s*(evaluate|eval|benchmark|test retrieval|score retrieval)\s*$', re.I)]),

    # ─── Pagination / context ────────────────────────────────────
    ('SHOW_MORE', [
        re.compile(r'^\s*(more|show more|next|next page|continue)\s*$', re.I),
    ]),
    ('CLEAR', [
        re.compile(r'^\s*(clear|reset|start over|new search|clear filters)\s*$', re.I),
    ]),

    # ─── Refine previous results ─────────────────────────────────
    ('REFINE_TYPE', [
        re.compile(r'\b(filter|narrow|refine|only|just)\b.*\b(books?|journals?|thes[ie]s|ebooks?|reference|cds?|dvds?|hindi|bound)\b', re.I),
        re.compile(r'^\s*(books?|journals?|thes[ie]s|ebooks?|reference|cds?|dvds?)\s+only\s*$', re.I),
    ]),
    ('REFINE_PUBLISHER', [
        re.compile(r'\b(filter|narrow|refine)\b.*\b(publisher|by)\b\s+(.+)', re.I),
        re.compile(r'^\s*publisher\s*[:\s]\s*(.+)', re.I),
    ]),
    ('REFINE_PLACE', [
        re.compile(r'\b(filter|narrow|refine)\b.*\b(place|location|city|from)\b\s+(.+)', re.I),
    ]),

    # ─── Persona-based recommendations ─────────────────────────────
    ('RECOMMEND_PERSONA', [
        re.compile(r'^\s*(recommend\s+for\s+me|my\s+recommend|for\s+me|what\s+should\s+i\s+read|personalized?|books?\s+for\s+me)\s*$', re.I),
        re.compile(r'^\s*(recommend|suggest)\s+(me|personalized?)\s*$', re.I),
        re.compile(r'^\s*based\s+on\s+my\s+(interest|profile|history|search)', re.I),
    ]),
    ('MY_PROFILE', [
        re.compile(r'^\s*(my\s+profile|my\s+interests?|show\s+profile|profile|who\s+am\s+i)\s*$', re.I),
    ]),

    # ─── Specific searches ───────────────────────────────────────
    ('SEARCH_ISBN', [
        re.compile(r'\bisbn\s*[:\-]?\s*([\d\-Xx ]{8,})', re.I),
        re.compile(r'^\s*([\d]{10,13})\s*$'),
    ]),
    ('SEARCH_AUTHOR', [
        re.compile(r'\b(?:books?\s+by|author|written\s+by|works?\s+of|by\s+author)\s+(.+)', re.I),
    ]),
    ('RECOMMEND_QUERY', [
        re.compile(r'\b(?:recommend|suggest)\s+(?:me\s+)?(?:books?\s+)?(?:on|about|for|related\s+to)\s+(.+)', re.I),
        re.compile(r'\b(?:recommend|suggest)\s+(?:me\s+)?(?:something|books?)\s+(?:on|about|for)\s+(.+)', re.I),
        re.compile(r'\b(?:i\s+(?:want|need|am\s+interested\s+in)\s+(?:books?\s+)?(?:on|about|for))\s+(.+)', re.I),
    ]),
    ('RECOMMEND', [
        re.compile(r'\b(?:similar\s+to|books?\s+like|related\s+to)\s+(.+)', re.I),
    ]),

    # ─── Type-based listing ──────────────────────────────────────
    ('LIST_TYPE', [
        re.compile(r'\b(?:show|list|display|find|get|all)\s+(?:me\s+)?(?:all\s+)?(?:the\s+)?(journals?|thes[ie]s|ebooks?|e-?books?|reference|cds?|dvds?|hindi|bound\s*volumes?)\b', re.I),
        re.compile(r'\b(journals?|thes[ie]s|ebooks?|cds?|dvds?)\b.*\b(list|show|find)\b', re.I),
    ]),

    # ─── Stats ───────────────────────────────────────────────────
    ('STATS', [
        re.compile(r'\b(how many|total|count|number|statistics|stats|collection|catalog)\b', re.I),
    ]),

    # ─── General book search (catch-all) ─────────────────────────
    ('SEARCH_BOOK', [
        re.compile(r'\b(?:search|find|look|recommend|suggest|books?\s+(?:on|about))\s+(.+)', re.I),
        re.compile(r'\b(?:i\s+(?:want|need|am looking)\s+(?:for)?)\s+(.+)', re.I),
    ]),
]


def classify(text):
    """Return (intent_name, extracted_data)."""
    text = text.strip()
    for intent_name, patterns in INTENT_RULES:
        for pat in patterns:
            m = pat.search(text)
            if m:
                # Try to extract the most useful capture group
                data = None
                if m.lastindex:
                    data = m.group(m.lastindex).strip()
                return intent_name, data
    # Fallback: treat as book search
    return 'SEARCH_BOOK', text


def _extract_type_name(text):
    """Pull a canonical type name from user text."""
    t = text.lower()
    if 'journal' in t:    return 'Journal'
    if 'thes' in t:       return 'Thesis'
    if 'ebook' in t or 'e-book' in t: return 'eBook'
    if 'reference' in t:  return 'Reference'
    if 'cd' in t or 'dvd' in t: return 'CD/DVD'
    if 'hindi' in t:      return 'Hindi Book'
    if 'bound' in t:      return 'Bound Volume'
    if 'book' in t:       return 'Book'
    return text.strip()


# ══════════════════════════════════════════════════════════════════
#  5.  RESPONSE FORMATTER
# ══════════════════════════════════════════════════════════════════

def fmt_book(rec, idx, show_sim=False):
    """Format a single book record for terminal display."""
    parts = []
    parts.append(f'  {Fore.WHITE}{Style.BRIGHT}[{idx}]{Style.RESET_ALL} ')
    parts.append(f'{Fore.YELLOW}{rec["title"]}{Style.RESET_ALL}')
    if rec.get('author'):
        parts.append(f'\n      {Fore.CYAN}Author:{Style.RESET_ALL} {rec["author"]}')
    meta = []
    if rec.get('publisher'):
        meta.append(f'Publisher: {rec["publisher"]}')
    if rec.get('type'):
        meta.append(f'Type: {rec["type"]}')
    if rec.get('place'):
        meta.append(f'Place: {rec["place"]}')
    if rec.get('pages'):
        meta.append(f'Pages: {rec["pages"]}')
    if rec.get('isbn'):
        meta.append(f'ISBN: {rec["isbn"]}')
    if meta:
        parts.append(f'\n      {Fore.WHITE}' + '  |  '.join(meta) + Style.RESET_ALL)
    if show_sim and rec.get('_similarity') is not None:
        pct = rec['_similarity'] * 100
        parts.append(f'\n      {Fore.MAGENTA}Similarity: {pct:.1f}%{Style.RESET_ALL}')
    if rec.get('summary'):
        snip = rec['summary'][:180]
        if len(rec['summary']) > 180:
            snip += ' …'
        parts.append(f'\n      {Fore.GREEN}Summary:{Style.RESET_ALL} {snip}')
    return ''.join(parts)


def show_page(results, page, total, label='Results', show_sim=False):
    """Display one page of results."""
    start = page * PAGE_SIZE
    end   = min(start + PAGE_SIZE, len(results))
    total_pages = math.ceil(len(results) / PAGE_SIZE)

    print(f'\n  {Fore.CYAN}{Style.BRIGHT}── {label} ──{Style.RESET_ALL}  '
          f'Showing {start+1}–{end} of {total}  '
          f'(page {page+1}/{total_pages})')
    print()

    for i in range(start, end):
        print(fmt_book(results[i], i + 1, show_sim=show_sim))
        print()

    if end < len(results):
        remaining = len(results) - end
        print(f'  {Fore.WHITE}Type {Fore.YELLOW}"more"{Fore.WHITE} to see next {min(remaining, PAGE_SIZE)} results '
              f'({remaining} remaining){Style.RESET_ALL}')


# ══════════════════════════════════════════════════════════════════
#  6.  CONVERSATION MEMORY
# ══════════════════════════════════════════════════════════════════

class Conversation:
    """Tracks context for multi-turn interaction."""
    def __init__(self, profile=None):
        self.profile = profile      # UserProfile told which books were shown
        self.reset()

    def reset(self):
        self.last_results = []
        self.last_query   = ''
        self.page         = 0
        self.label        = 'Results'
        self.show_sim     = False

    def store(self, results, query='', label='Results', show_sim=False):
        self.last_results = results
        self.last_query   = query
        self.page         = 0
        self.label        = label
        self.show_sim     = show_sim

    def has_results(self):
        return len(self.last_results) > 0

    def show_current_page(self):
        show_page(self.last_results, self.page, len(self.last_results),
                  self.label, self.show_sim)
        if self.profile is not None:
            start = self.page * PAGE_SIZE
            self.profile.add_seen_books(self.last_results[start:start + PAGE_SIZE])

    def next_page(self):
        max_page = math.ceil(len(self.last_results) / PAGE_SIZE) - 1
        if self.page < max_page:
            self.page += 1
            self.show_current_page()
            return True
        else:
            print(f'\n  {Fore.YELLOW}No more results to show.{Style.RESET_ALL}')
            return False


# ══════════════════════════════════════════════════════════════════
#  7.  MAIN CHATBOT LOOP
# ══════════════════════════════════════════════════════════════════

def print_banner():
    print(f"""
{Fore.YELLOW}{Style.BRIGHT}╔══════════════════════════════════════════════════════════════╗
║         IIT Delhi Central Library — Book Chatbot             ║
╚══════════════════════════════════════════════════════════════╝{Style.RESET_ALL}
  {Fore.CYAN}Type a query to search books, or type {Fore.YELLOW}"help"{Fore.CYAN} for commands.{Style.RESET_ALL}
  {Fore.CYAN}Type {Fore.YELLOW}"quit"{Fore.CYAN} to exit.{Style.RESET_ALL}
""")


def print_help():
    print(f"""
  {Fore.YELLOW}{Style.BRIGHT}Available Commands:{Style.RESET_ALL}

  {Fore.GREEN}Search:{Style.RESET_ALL}
    machine learning          Search by keywords (title, author, publisher)
    books on algorithms       Search by topic
    books by Cormen           Search by author
    isbn 978-0-13-468599      Search by ISBN

  {Fore.GREEN}Filter:{Style.RESET_ALL}
    show journals             List items by type
    filter by Springer        Narrow previous results by publisher
    narrow to theses          Narrow previous results by type
    filter place New Delhi    Narrow by publication place

  {Fore.GREEN}Recommendations:{Style.RESET_ALL}
    recommend on <topic>      Semantic recommendation (uses AI embeddings)
    suggest books for <topic> Find books related to a concept/topic
    similar to <book title>   Find books with similar content
    recommend for me          Suggestions based on this session's searches
    my profile                Show your searches and interests

  {Fore.GREEN}Navigation:{Style.RESET_ALL}
    more                      Show next page of results
    clear                     Reset search / clear filters

  {Fore.GREEN}Info & Evaluation:{Style.RESET_ALL}
    stats                     Show catalog statistics
    evaluate                  Run retrieval benchmark (P@K, MRR, NDCG)
    help                      Show this help message
    quit                      Exit the chatbot
""")


def print_stats(records):
    types = defaultdict(int)
    pubs  = defaultdict(int)
    n_sum = 0
    for r in records:
        types[r.get('type') or 'Unknown'] += 1
        if r.get('publisher'):
            pubs[r['publisher']] += 1
        if r.get('summary'):
            n_sum += 1

    print(f'\n  {Fore.CYAN}{Style.BRIGHT}── Catalog Statistics ──{Style.RESET_ALL}')
    print(f'  Total unique records: {Fore.YELLOW}{len(records):,}{Style.RESET_ALL}')
    print(f'  Records with summaries: {Fore.YELLOW}{n_sum:,}{Style.RESET_ALL}')
    print(f'\n  {Fore.GREEN}By Item Type:{Style.RESET_ALL}')
    for t, c in sorted(types.items(), key=lambda x: -x[1]):
        bar = '█' * min(c // 1000, 40)
        print(f'    {t:20s} {c:>7,}  {Fore.CYAN}{bar}{Style.RESET_ALL}')
    print(f'\n  {Fore.GREEN}Top 10 Publishers:{Style.RESET_ALL}')
    for p, c in sorted(pubs.items(), key=lambda x: -x[1])[:10]:
        print(f'    {p:40s} {c:>6,}')


def connect_planner(records):
    """The small model that turns full questions into query plans (query_distillation/), or None if not set up."""
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'query_distillation')
    if folder not in sys.path:
        sys.path.append(folder)
    try:
        from answerer import connect
    except ImportError:
        return None
    return connect(records)


def main():
    colorama_init()
    print_banner()

    # ── Load data ────────────────────────────────────────────────
    records = load_catalog()
    idx     = SearchIndex(records)
    rec_eng = RecommendationEngine(records)
    sem_rec = SemanticRecommender(records)

    # ── Build hybrid retrieval pipeline ──────────────────────────
    ce_reranker = CrossEncoderReranker()
    q_expander  = QueryExpander(sem_rec, idx) if sem_rec.ready else None
    hybrid      = HybridRetriever(idx, sem_rec, ce_reranker, q_expander)

    # ── Persona-based recommendation ─────────────────────────────
    persona_rec = PersonaRecommender(sem_rec)
    user_profile = UserProfile()
    ctx         = Conversation(user_profile)

    def remember_interest(topic):
        """Add a successful topic search to the user's profile."""
        vec = None
        if sem_rec.ready:
            vec = sem_rec.model.encode([topic], normalize_embeddings=True)[0]
        user_profile.add_query(topic, vec)

    def hint_spelling(query):
        """Suggest a corrected query alongside results, if it looks misspelled."""
        suggestion = idx.suggest_query(query)
        if suggestion and _tokenize(suggestion) != _tokenize(query):
            print(f'  {Fore.CYAN}Did you mean: {Fore.WHITE}{Style.BRIGHT}'
                  f'"{suggestion}"{Style.RESET_ALL}{Fore.CYAN}?{Style.RESET_ALL}')

    planner = connect_planner(records)

    print(f'\n  {Fore.GREEN}{Style.BRIGHT}Ready!{Style.RESET_ALL} '
          f'Search across {len(records):,} books. '
          f'Pipeline: {Fore.CYAN}{hybrid.mode}{Style.RESET_ALL}')
    if persona_rec.ready:
        print(f'  {Fore.MAGENTA}📊 Persona engine active — '
              f'search a few topics, then type "recommend for me"{Style.RESET_ALL}')
    if planner:
        print(f'  {Fore.MAGENTA}🧠 Question model active — '
              f'try "How many books on heat transfer are from Springer?"{Style.RESET_ALL}')
    print()

    # ── REPL ─────────────────────────────────────────────────────
    while True:
        try:
            user_input = input(f'{Fore.YELLOW}  ▶ {Style.RESET_ALL}').strip()
        except (EOFError, KeyboardInterrupt):
            print(f'\n  {Fore.CYAN}Goodbye!{Style.RESET_ALL}')
            break

        if not user_input:
            continue

        intent, data = classify(user_input)

        # ── Full questions go to the small model; None = handle as before ──
        reply = planner.answer(user_input) if planner else None
        if reply and reply.search:
            intent, data = 'SEARCH_BOOK', reply.search
        elif reply and reply.author:
            intent, data = 'SEARCH_AUTHOR', reply.author
        elif reply:
            print(f'\n  {Fore.GREEN}{reply.text}{Style.RESET_ALL}')
            if reply.results:
                ctx.store(reply.results, query=user_input, label='Results')
                ctx.show_current_page()
            continue

        # ── QUIT ─────────────────────────────────────────────────
        if intent == 'QUIT':
            print(f'\n  {Fore.CYAN}Goodbye! Happy reading! 📚{Style.RESET_ALL}\n')
            break

        # ── GREETING ─────────────────────────────────────────────
        elif intent == 'GREETING':
            print(f'\n  {Fore.GREEN}Hello! 👋 Welcome to the IIT Delhi Library chatbot.{Style.RESET_ALL}')
            print(f'  Type {Fore.YELLOW}"help"{Style.RESET_ALL} to see what I can do.\n')

        # ── HELP ─────────────────────────────────────────────────
        elif intent == 'HELP':
            print_help()

        # ── STATS ────────────────────────────────────────────────
        elif intent == 'STATS':
            print_stats(records)

        # ── EVALUATE ─────────────────────────────────────────────
        elif intent == 'EVALUATE':
            evaluator = RetrievalEvaluator(idx, records)
            evaluator.run_benchmark(k_values=(5, 10, 20))

        # ── SHOW MORE ────────────────────────────────────────────
        elif intent == 'SHOW_MORE':
            if ctx.has_results():
                ctx.next_page()
            else:
                print(f'\n  {Fore.YELLOW}No previous results. Try searching first.{Style.RESET_ALL}')

        # ── CLEAR ────────────────────────────────────────────────
        elif intent == 'CLEAR':
            ctx.reset()
            print(f'\n  {Fore.GREEN}Cleared. Ready for a new search.{Style.RESET_ALL}')

        # ── REFINE BY TYPE ───────────────────────────────────────
        elif intent == 'REFINE_TYPE':
            type_name = _extract_type_name(data or user_input)
            source = ctx.last_results if ctx.has_results() else None
            results = idx.filter_type(type_name, source)
            if results:
                ctx.store(results, label=f'{type_name}s' + (' (filtered)' if source else ''))
                ctx.show_current_page()
            else:
                print(f'\n  {Fore.YELLOW}No {type_name}s found'
                      f'{" in previous results" if source else ""}.{Style.RESET_ALL}')

        # ── REFINE BY PUBLISHER ──────────────────────────────────
        elif intent == 'REFINE_PUBLISHER':
            pub = data or ''
            # Clean: remove "publisher", "by" from the extracted text
            pub = re.sub(r'\b(publisher|by|filter|narrow|refine)\b', '', pub, flags=re.I).strip()
            if not pub:
                print(f'\n  {Fore.YELLOW}Please specify a publisher name.{Style.RESET_ALL}')
            else:
                source = ctx.last_results if ctx.has_results() else None
                results = idx.filter_publisher(pub, source)
                if results:
                    ctx.store(results, label=f'Publisher: {pub}' + (' (filtered)' if source else ''))
                    ctx.show_current_page()
                else:
                    print(f'\n  {Fore.YELLOW}No books found for publisher "{pub}"'
                          f'{" in previous results" if source else ""}.{Style.RESET_ALL}')

        # ── REFINE BY PLACE ──────────────────────────────────────
        elif intent == 'REFINE_PLACE':
            place = data or ''
            place = re.sub(r'\b(place|location|city|from|filter|narrow|refine)\b', '', place, flags=re.I).strip()
            if not place:
                print(f'\n  {Fore.YELLOW}Please specify a place name.{Style.RESET_ALL}')
            else:
                source = ctx.last_results if ctx.has_results() else None
                results = idx.filter_place(place, source)
                if results:
                    ctx.store(results, label=f'Place: {place}' + (' (filtered)' if source else ''))
                    ctx.show_current_page()
                else:
                    print(f'\n  {Fore.YELLOW}No books found from "{place}"'
                          f'{" in previous results" if source else ""}.{Style.RESET_ALL}')

        # ── ISBN SEARCH ──────────────────────────────────────────
        elif intent == 'SEARCH_ISBN':
            isbn = data or re.sub(r'[^\dXx\-]', '', user_input)
            results = idx.search_isbn(isbn)
            if results:
                ctx.store(results, label=f'ISBN: {isbn}')
                ctx.show_current_page()
            else:
                print(f'\n  {Fore.YELLOW}No book found with ISBN "{isbn}".{Style.RESET_ALL}')

        # ── AUTHOR SEARCH ────────────────────────────────────────
        elif intent == 'SEARCH_AUTHOR':
            author = data or ''
            if not author:
                print(f'\n  {Fore.YELLOW}Please specify an author name.{Style.RESET_ALL}')
            else:
                results = idx.search_author(author)
                if results:
                    ctx.store(results, label=f'Author: {author}')
                    ctx.show_current_page()
                else:
                    # Try spell correction
                    suggestion = idx.suggest_query(author)
                    if suggestion:
                        print(f'\n  {Fore.YELLOW}No results for "{author}".{Style.RESET_ALL}')
                        print(f'  {Fore.CYAN}Did you mean: {Fore.WHITE}{Style.BRIGHT}"{suggestion}"{Style.RESET_ALL}{Fore.CYAN}?{Style.RESET_ALL}')
                        print(f'  Type {Fore.YELLOW}y{Style.RESET_ALL} to search, or enter a new query.')
                        try:
                            ans = input(f'{Fore.YELLOW}  ▶ {Style.RESET_ALL}').strip().lower()
                        except (EOFError, KeyboardInterrupt):
                            continue
                        if ans in ('y', 'yes'):
                            results = idx.search_author(suggestion)
                            if results:
                                ctx.store(results, label=f'Author: {suggestion}')
                                ctx.show_current_page()
                            else:
                                print(f'\n  {Fore.YELLOW}Still no results for "{suggestion}".{Style.RESET_ALL}')
                    else:
                        print(f'\n  {Fore.YELLOW}No books found for author "{author}".{Style.RESET_ALL}')

        # ── PERSONA RECOMMENDATIONS ──
        elif intent == 'RECOMMEND_PERSONA':
            results, err = persona_rec.recommend(user_profile, top_k=20)
            if err:
                print(f'\n  {Fore.YELLOW}{err}{Style.RESET_ALL}')
            elif results:
                ctx.store(results, label='Recommended for you', show_sim=True)
                ctx.show_current_page()
            else:
                print(f'\n  {Fore.YELLOW}No new recommendations left.{Style.RESET_ALL}')

        # ── MY PROFILE ──
        elif intent == 'MY_PROFILE':
            print(f'\n  {Fore.CYAN}{Style.BRIGHT}Your profile{Style.RESET_ALL}')
            for line in user_profile.get_summary().splitlines():
                print(f'    {line}')

        # ── RECOMMEND BY QUERY (semantic) ─────────────────────────
        elif intent == 'RECOMMEND_QUERY':
            query = data or ''
            if not query:
                print(f'\n  {Fore.YELLOW}Please specify a topic. '
                      f'E.g.: recommend books on vector space{Style.RESET_ALL}')
            elif sem_rec.ready:
                results, err = sem_rec.recommend_by_query(query, top_k=20)
                if err:
                    print(f'\n  {Fore.YELLOW}{err}{Style.RESET_ALL}')
                elif results:
                    remember_interest(query)
                    ctx.store(results, label=f'Recommended for: {query}', show_sim=True)
                    ctx.show_current_page()
                else:
                    print(f'\n  {Fore.YELLOW}No recommendations found.{Style.RESET_ALL}')
            else:
                # Fallback to keyword search if semantic not available
                print(f'\n  {Fore.YELLOW}Semantic recommender not loaded. '
                      f'Falling back to keyword search...{Style.RESET_ALL}')
                results = idx.search(query, max_results=20)
                if results:
                    ctx.store(results, label=f'Search: {query}')
                    ctx.show_current_page()
                else:
                    print(f'\n  {Fore.YELLOW}No results found for "{query}".{Style.RESET_ALL}')

        # ── RECOMMEND SIMILAR (by book title) ────────────────────
        elif intent == 'RECOMMEND':
            title = data or ''
            title = re.sub(r'\b(similar|to|recommend|like|books?|related)\b', '', title, flags=re.I).strip()
            if not title:
                print(f'\n  {Fore.YELLOW}Please specify a book title. '
                      f'E.g.: similar to Introduction to Algorithms{Style.RESET_ALL}')
            else:
                # Try TF-IDF first (if book has summary)
                results, err = rec_eng.recommend(title, top_k=10)
                if err and sem_rec.ready:
                    # Fallback: use semantic similarity on the title as query
                    results, err = sem_rec.recommend_by_query(title, top_k=10)
                if err:
                    print(f'\n  {Fore.YELLOW}{err}{Style.RESET_ALL}')
                elif results:
                    remember_interest(title)
                    ctx.store(results, label=f'Similar to: {title}', show_sim=True)
                    ctx.show_current_page()
                else:
                    print(f'\n  {Fore.YELLOW}No similar books found.{Style.RESET_ALL}')

        # ── LIST BY TYPE ─────────────────────────────────────────
        elif intent == 'LIST_TYPE':
            type_name = _extract_type_name(data or user_input)
            results = idx.filter_type(type_name)
            if results:
                ctx.store(results, label=f'{type_name}s')
                ctx.show_current_page()
            else:
                print(f'\n  {Fore.YELLOW}No {type_name}s found in the catalog.{Style.RESET_ALL}')

        # ── GENERAL BOOK SEARCH (Hybrid Pipeline) ─────────────────
        elif intent == 'SEARCH_BOOK':
            query = data or user_input
            # Clean intent trigger words
            query = re.sub(
                r'\b(search|find|look\s*for|books?\s*(on|about)|show\s*me|'
                r'i\s*(want|need|am looking)\s*(for)?|please|can you)\b',
                '', query, flags=re.I
            ).strip()
            if not query:
                query = user_input  # fallback to raw input

            results = hybrid.search(query)

            if results:
                remember_interest(query)
                ctx.store(results, query=query, label=f'Search: {query}')
                ctx.show_current_page()
                hint_spelling(query)
            else:
                # ── Spell correction ─────────────────────────────
                suggestion = idx.suggest_query(query)
                if suggestion and suggestion != query:
                    print(f'\n  {Fore.YELLOW}No results for "{query}".{Style.RESET_ALL}')
                    print(f'  {Fore.CYAN}Did you mean: {Fore.WHITE}{Style.BRIGHT}"{suggestion}"{Style.RESET_ALL}{Fore.CYAN}?{Style.RESET_ALL}')
                    print(f'  Type {Fore.YELLOW}y{Style.RESET_ALL} to search, or enter a new query.')
                    try:
                        ans = input(f'{Fore.YELLOW}  ▶ {Style.RESET_ALL}').strip().lower()
                    except (EOFError, KeyboardInterrupt):
                        continue
                    if ans in ('y', 'yes'):
                        results = hybrid.search(suggestion)
                        if results:
                            remember_interest(suggestion)
                            ctx.store(results, query=suggestion, label=f'Search: {suggestion}')
                            ctx.show_current_page()
                        else:
                            print(f'\n  {Fore.YELLOW}Still no results for "{suggestion}".{Style.RESET_ALL}')
                else:
                    print(f'\n  {Fore.YELLOW}No results for "{query}". Try different keywords.{Style.RESET_ALL}')

        # ── Unknown ──────────────────────────────────────────────
        else:
            print(f'\n  {Fore.YELLOW}Not sure what you mean. Type {Fore.WHITE}"help"{Fore.YELLOW} for available commands.{Style.RESET_ALL}')


if __name__ == '__main__':
    main()
