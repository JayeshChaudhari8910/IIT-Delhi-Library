"""
Small fixes to a model's plan before it runs, using the catalogue and the user's question. No model code.

  author   'Thomas Sherwood' -> 'Sherwood, Thomas', if only the second is in the catalogue
  lookup   a title the user quoted exactly as catalogued wins over the model's respelling of it
  topic    'psychoogy' -> 'psychology': a rare word one typing slip away from a far more common one
  place    'publisher: Dordrecht' -> 'place: Dordrecht', if it is a known place and no known publisher
  type     dropped if it isn't a catalogue type ('Work'); added if the question names one the plan left out ('journals on ...')
  count    becomes a list unless the user asked for a number ('machine learning' is not 'how many ...')

A plan that is already fine comes back unchanged. Model scores are always measured without this step.
"""
import copy
import re
from difflib import SequenceMatcher

from catalog import TYPE_KEYS, TYPE_WORDS, norm, place_key, publisher_key, stem, words

RARE, RATIO, MIN_COMMON, MIN_LEN = 20, 50, 5, 5       # same idea as the chatbot's typo rule
_NUMBER = re.compile(r"\b(how many|how much|number of|no\.? of|count|total)\b", re.I)
_QUOTED = re.compile(r'"([^"]+)"|“([^”]+)”')


def _one_slip(a, b):
    """True if one letter added, dropped, changed, or two neighbours swapped turns a into b."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    x, y = a[i:], b[i:]
    return x[1:] == y or x == y[1:] or x[1:] == y[1:] or (len(x) > 1 and x[1::-1] == y[:2] and x[2:] == y[2:])


def fix_word(word, cat):
    s = stem(word)
    own = len(cat.by_stem.get(s, ()))
    if len(s) < MIN_LEN or own > RARE:
        return word
    near = {w: len(ids) for w, ids in cat.by_stem.items()
            if abs(len(w) - len(s)) <= 1 and len(ids) >= max(MIN_COMMON, RATIO * own) and _one_slip(s, w)}
    return max(near, key=near.get) if near else word


def fix_author(name, cat):
    known = cat.by["author"]
    if norm(name) in known or "," in name:
        return name
    parts = name.split()
    flips = [f"{' '.join(parts[k:])}, {' '.join(parts[:k])}" for k in range(len(parts) - 1, 0, -1)]
    return next((f for f in flips if norm(f) in known), name)


def fix_title(title, question, cat):
    quoted = [a or b for a, b in _QUOTED.findall(question)]
    alike = [(SequenceMatcher(None, norm(title), norm(q)).ratio(), q) for q in quoted if cat.with_title(q)]
    best = max(alike, default=(0, None))
    return best[1] if best[0] >= 0.8 and norm(best[1]) != norm(title) else title


def _named_type(question, flt):
    """The one type the question asks for, or None. 'Book' says little, and 'reference' or a topic word may mean something else."""
    text = _QUOTED.sub(" ", question)
    named = [t for t, p in TYPE_WORDS.items() if t not in ("Book", "Reference") and p.search(text)]
    topic = " ".join(x for x in flt.get("title_has", []) if isinstance(x, str)) if isinstance(flt.get("title_has", []), list) else ""
    return named[0] if len(named) == 1 and not TYPE_WORDS[named[0]].search(topic) else None


def repair(plan, question, cat):
    """A corrected copy of the plan. Malformed plans are returned as they are, for validate() to reject."""
    if not isinstance(plan, dict):
        return plan
    plan = copy.deepcopy(plan)
    flt, lookups = plan.get("filter"), plan.get("lookups")
    if plan.get("op") == "count" and not _NUMBER.search(question):
        plan["op"] = "list"
    for lk in lookups if isinstance(lookups, list) else []:
        if isinstance(lk, dict) and isinstance(lk.get("title"), str):
            lk["title"] = fix_title(lk["title"], question, cat)
    if isinstance(flt, dict):
        for k in ("author", "not_author"):
            if isinstance(flt.get(k), str) and not flt[k].startswith("$"):
                flt[k] = fix_author(flt[k], cat)
        pub = flt.get("publisher")
        if (isinstance(pub, str) and not pub.startswith("$") and "place" not in flt
                and publisher_key(pub) not in cat.by["publisher"] and place_key(pub) in cat.by["place"]):
            flt["place"] = flt.pop("publisher")
        if isinstance(flt.get("type"), str) and flt["type"].strip().lower() not in TYPE_KEYS and len(flt) > 1:
            del flt["type"]
        if flt and "type" not in flt and _named_type(question, flt):
            flt["type"] = _named_type(question, flt)
        if isinstance(flt.get("title_has"), list):
            flt["title_has"] = [_fix_phrase(x, cat) if isinstance(x, str) else x for x in flt["title_has"]]
    return plan


def _fix_phrase(phrase, cat):
    old = words(phrase)
    new = [fix_word(w, cat) for w in old]
    return " ".join(new) if new != old else phrase
