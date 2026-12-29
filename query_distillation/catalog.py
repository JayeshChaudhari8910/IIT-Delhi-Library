"""
The library catalogue, normalised and indexed so query plans run quickly.

Records come from load_catalog() in library_chatbot.py, so page counts, places and duplicates are
handled exactly as in the chatbot.
"""
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from library_chatbot import load_catalog  # noqa: E402

TYPES = ["Book", "Journal", "Thesis", "eBook", "Bound Volume", "Reference", "CD/DVD", "Hindi Book"]
TYPE_KEYS = {t.lower(): t for t in TYPES}
# How people write each type
TYPE_WORDS = {t: re.compile(rf"(?<![\w-])(?:{p})(?!\w)", re.I) for t, p in {
    "Book": r"(?<!hindi )(?<!reference )books?", "Journal": r"journals?", "Thesis": r"thes[ie]s|dissertations?",
    "eBook": r"e-?books?", "Bound Volume": r"bound[- ]volumes?", "Reference": r"reference(?: books?)?",
    "CD/DVD": r"cds?|dvds?", "Hindi Book": r"hindi books?"}.items()}


# ── normalisation ─────────────────────────────────────────────────────
def words(text):
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c)).lower().replace("'", "").replace("’", "")
    return re.findall(r"[^\W_]+", text)


def norm(text):
    return " ".join(words(text))


def stem(word):
    """Only folds plurals, so 'network' matches 'networks'."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")) else word


def stems(text):
    return [stem(w) for w in words(text)]


_PUB_NOISE = {"inc", "ltd", "limited", "co", "com", "company", "corp", "corporation", "pub", "publ", "publication",
              "publications", "publisher", "publishers", "publishing", "house", "verlag", "and", "sons", "the", "press"}
_PUB_ALIAS = {"john wiley": "wiley", "elsevier science": "elsevier", "springer new york": "springer",
              "institute of elecctrical electronics engineers": "ieee",
              "institute of electrical electronics engineers": "ieee"}


def publisher_words(text):
    return " ".join(w for w in words(text) if w not in _PUB_NOISE)


def publisher_key(name):
    """'Springer-Verlag New York Inc.,' and 'Springer' -> 'springer'. Regional companies such as
    'Tata McGraw-Hill' or 'Prentice Hall of India' stay separate."""
    name = re.split(r"\(|https?:|,?\s*from\s*\d{4}", name or "", flags=re.I)[0]
    key = publisher_words(name)
    return _PUB_ALIAS.get(key, key)


def place_key(name):
    return "".join(words(name))          # New York / NewYork / New-York


# ── people ────────────────────────────────────────────────────────────
_NOT_A_PERSON = {"ed", "eds", "editor", "editors", "jr", "sr", "inc", "ltd", "and", "of", "on", "for", "the",
                 "university", "institute", "conference", "society", "department", "association", "committee",
                 "et", "al", "dr", "prof"}


def split_author(raw):
    """'Robinson, James W.' -> ('robinson', ['james', 'w']); None unless written 'Surname, Given'."""
    if not raw or raw.rstrip(" ,.;").count(",") != 1 or re.search(r"[\d&();/]", raw):
        return None
    surname, given = (words(x) for x in raw.rstrip(" ,.;").split(","))
    if not (1 <= len(surname) <= 3 and 1 <= len(given) <= 4) or _NOT_A_PERSON & set(surname + given):
        return None
    return " ".join(surname), given


def display_author(raw):
    """Tidy spacing and trailing punctuation, keeping the dot of a final initial: 'Xiao,  Gang.' -> 'Xiao, Gang'."""
    name = re.sub(r"\s*,\s*", ", ", " ".join(raw.split())).rstrip(" ,;")
    return name if re.search(r"\b[A-Za-z]\.$", name) else name.rstrip(".")


def unambiguous_authors(raw_names):
    """{normalised name: display name} for full names that no other catalogue name could also refer to.

    'Robinson, J.' is rejected when 'Robinson, Joan' exists. Names without a comma can be in either order,
    so both readings count as possible clashes. A bare 'Robinson' never clashes: exact matching skips it.
    """
    by_initial = defaultdict(set)          # (surname, first initial) -> normalised names
    people = {}
    for raw in raw_names:
        key, person = norm(raw), split_author(raw)
        if person:
            by_initial[person[0], person[1][0][0]].add(key)
            people.setdefault(key, (person, display_author(raw)))
        else:
            w = words(raw)
            if len(w) > 1:
                by_initial[w[0], w[1][0]].add(key)
                by_initial[w[-1], w[0][0]].add(key)
    return {k: shown for k, ((surname, given), shown) in people.items()
            if by_initial[surname, given[0][0]] == {k}}


# ── index ─────────────────────────────────────────────────────────────
class Catalog:
    def __init__(self, records):
        self.records = records
        self.all_ids = set(range(len(records)))
        self.by = {f: defaultdict(set) for f in ("author", "publisher", "place", "type", "title")}
        self.by_stem = defaultdict(set)
        self.title_stems = []
        self.pages = {}
        self.publisher_of = {}
        labels = {"publisher": defaultdict(Counter), "place": defaultdict(Counter)}
        for i, r in enumerate(records):
            st = stems(r["title"])
            self.title_stems.append(f" {' '.join(st)} ")
            for s in set(st):
                self.by_stem[s].add(i)
            pub, place = publisher_key(r["publisher"]), place_key(r["place"])
            for field, key in (("title", norm(r["title"])), ("author", norm(r["author"])), ("publisher", pub),
                               ("place", place), ("type", r["type"] if r["type"] in TYPES else "")):
                if key:
                    self.by[field][key].add(i)
            if pub:
                self.publisher_of[i] = pub
                labels["publisher"][pub][re.split(r"\(|https?:|,?\s*from\s*\d{4}", r["publisher"], flags=re.I)[0].strip(" ,.")] += 1
            if place:
                labels["place"][place][r["place"].strip(" ,.:;")] += 1
            if r["pages"]:
                self.pages[i] = r["pages"]
        self.known = {f: set().union(*ids.values()) for f, ids in self.by.items()}
        self._phrases = {}
        self.label = {f: {k: c.most_common(1)[0][0] for k, c in d.items()} for f, d in labels.items()}

    @classmethod
    def load(cls):
        return cls(load_catalog())

    def title_has(self, phrase):
        """Ids whose title contains the phrase as whole words (plurals folded)."""
        st = tuple(stems(phrase))
        if not st:
            return set()
        if st not in self._phrases:
            self._phrases[st] = self._find_phrase(st)
        return self._phrases[st]

    def _find_phrase(self, st):
        ids = set.intersection(*(self.by_stem.get(s, set()) for s in st))
        needle = f" {' '.join(st)} "
        return {i for i in ids if needle in self.title_stems[i]} if len(st) > 1 else ids

    def with_title(self, title):
        return self.by["title"].get(norm(title), set())
