"""
Query plans: validation, execution, scoring and the reasoning check. No GPU or model code.

{"lookups": [{"id": "a", "title": "...", "field": "author|publisher|place|pages"}],      # optional
 "filter": {"title_has": ["..."], "author": "..|$a", "publisher": .., "place": .., "type": ..,
            "pages_min": 1, "pages_max": 1, "not_author": .., "not_publisher": .., "exclude_lookup_title": true},
 "op": "list|count|top_publisher|shortest|longest|compare",
 "want": "longer|shorter"}                                                              # compare only

Page limits are inclusive ("under 400 pages" is pages_max 399). Records with an unknown value never match a
filter on that field, including the not_ filters: a book with no publisher is not proof of "not from X".
"""
import json
import re

from catalog import TYPE_KEYS, TYPE_WORDS, norm, place_key, publisher_key, publisher_words, stems

OPS = {"list", "count", "top_publisher", "shortest", "longest", "compare"}
LOOKUP_FIELDS = {"author", "publisher", "place", "pages"}
TEXT_FILTERS = {"author": "author", "publisher": "publisher", "place": "place",
                "not_author": "author", "not_publisher": "publisher"}
FILTERS = {"title_has", "type", "pages_min", "pages_max", "exclude_lookup_title", *TEXT_FILTERS}
_FORMAT_WORDS = {*OPS, *LOOKUP_FIELDS, *FILTERS, "filter", "lookups", "lookup", "op", "want", "longer", "shorter",
                 "a", "b", "$a", "$b", "true"}
KEYS = {"author": norm, "publisher": publisher_key, "place": place_key}


class PlanError(ValueError):
    """The plan is malformed or can't be run."""


def _need(ok, message):
    if not ok:
        raise PlanError(message)


def _is_text(v):
    return isinstance(v, str) and bool(v.strip())


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def first_object(text):
    """The first complete JSON object in a model's text; anything after it (say, a stray bracket) is ignored."""
    return json.JSONDecoder().raw_decode(text[max(text.find("{"), 0):])[0]


def parse_plan(raw):
    """Accept a dict, or model text with ```json fences or a sentence around the object."""
    if isinstance(raw, str):
        try:
            raw = first_object(raw)
        except json.JSONDecodeError:
            raise PlanError("not JSON") from None
    _need(isinstance(raw, dict), "plan is not an object")
    return raw["plan"] if isinstance(raw.get("plan"), dict) else raw


def validate(plan):
    _need(set(plan) <= {"lookups", "filter", "op", "want"}, "unknown top-level key")
    op, lookups, flt = plan.get("op"), plan.get("lookups", []), plan.get("filter", {})
    _need(isinstance(op, str) and op in OPS, "unknown op")
    _need(isinstance(lookups, list) and isinstance(flt, dict), "lookups must be a list and filter an object")
    fields = {}
    for lk in lookups:
        _need(isinstance(lk, dict) and set(lk) == {"id", "title", "field"} and all(_is_text(v) for v in lk.values()),
              "a lookup needs id, title and field")
        _need(lk["field"] in LOOKUP_FIELDS, "unknown lookup field")
        _need(lk["id"] not in fields, "duplicate lookup id")
        fields[lk["id"]] = lk["field"]
    if op == "compare":
        _need(not flt, "compare takes no filter")
        _need(len(fields) == 2 and set(fields.values()) == {"pages"}, "compare needs two page lookups")
        _need(plan.get("want") in ("longer", "shorter"), "compare needs want: longer or shorter")
        return
    _need("want" not in plan, "want is only for compare")
    _need(set(flt) <= FILTERS, "unknown filter")
    _need(set(flt) - {"exclude_lookup_title"}, "at least one filter is needed")
    for k, v in flt.items():
        if k == "title_has":
            _need(isinstance(v, list) and v and all(_is_text(x) and stems(x) for x in v), "title_has must be a list of words")
        elif k in ("pages_min", "pages_max"):
            _need(_is_int(v), f"{k} must be an integer")
        elif k == "exclude_lookup_title":
            _need(isinstance(v, bool), "exclude_lookup_title must be true or false")
            _need(not v or lookups, "exclude_lookup_title needs a lookup")
        elif k == "type":
            _need(_is_text(v) and v.strip().lower() in TYPE_KEYS, "unknown type")
        else:
            _need(_is_text(v), f"{k} must be text")
            if v.startswith("$"):
                _need(fields.get(v[1:]) == TEXT_FILTERS[k], f"{k} refers to a missing or mismatched lookup")
            else:
                _need(KEYS[TEXT_FILTERS[k]](v), f"{k} is empty")


def resolve_lookups(plan, cat):
    """{lookup id: value}. Fails if the title is unknown or its records disagree on the value."""
    out = {}
    for lk in plan.get("lookups", []):
        ids = cat.with_title(lk["title"])
        _need(ids, f"title not found: {lk['title']}")
        values = {}
        for i in ids:
            v = cat.records[i][lk["field"]]
            if v:
                values.setdefault(v if lk["field"] == "pages" else KEYS[lk["field"]](v), v)
        _need(len(values) == 1, f"{lk['field']} of '{lk['title']}' is unknown or ambiguous")
        out[lk["id"]] = next(iter(values.values()))
    return out


def execute(plan, cat):
    """Run a plan. Returns {"kind": "records"|"number"|"publisher"|"title", "value": ...}."""
    validate(plan)
    found = resolve_lookups(plan, cat)
    op, flt = plan["op"], plan.get("filter", {})
    if op == "compare":
        a, b = plan["lookups"]
        pa, pb = found[a["id"]], found[b["id"]]
        _need(pa != pb, "both titles have the same length")
        return {"kind": "title", "value": norm((a if (pa > pb) == (plan["want"] == "longer") else b)["title"])}

    keep, drop = [], []
    for k, v in flt.items():
        if k == "title_has":
            keep += [cat.title_has(x) for x in v]
        elif k == "type":
            keep.append(cat.by["type"][TYPE_KEYS[v.strip().lower()]])
        elif k in TEXT_FILTERS:
            field = TEXT_FILTERS[k]
            ids = cat.by[field].get(KEYS[field](found[v[1:]] if v.startswith("$") else v), set())
            if k.startswith("not_"):
                drop.append((field, ids))
            else:
                keep.append(ids)
    ids = set.intersection(*keep) if keep else cat.all_ids
    for field, bad in drop:
        ids = (ids & cat.known[field]) - bad
    if "pages_min" in flt or "pages_max" in flt:
        lo, hi = flt.get("pages_min", 0), flt.get("pages_max", 10 ** 9)
        ids = {i for i in ids if lo <= cat.pages.get(i, -1) <= hi}
    if flt.get("exclude_lookup_title"):
        ids = ids - set().union(*(cat.with_title(lk["title"]) for lk in plan["lookups"]))

    if op == "count":
        return {"kind": "number", "value": len(ids)}
    if op == "top_publisher":
        counts = {}
        for i in ids:
            if i in cat.publisher_of:
                counts[cat.publisher_of[i]] = counts.get(cat.publisher_of[i], 0) + 1
        best = max(counts.values(), default=0)
        return {"kind": "publisher", "value": sorted(p for p, n in counts.items() if n == best)}
    if op in ("shortest", "longest"):
        sized = {i: cat.pages[i] for i in ids if i in cat.pages}
        best = (min if op == "shortest" else max)(sized.values(), default=None)
        ids = {i for i, n in sized.items() if n == best}
    return {"kind": "records", "value": sorted(ids)}


def score(raw, gold, cat):
    """Compare a model's plan with the correct answer. exact is the main measure; f1 only helps explain
    near misses on lists (for other answers it equals exact)."""
    res = {"valid": False, "exact": False, "f1": 0.0, "error": None}
    try:
        got = execute(parse_plan(raw), cat)
    except PlanError as e:
        res["error"] = str(e)
        return res
    res["valid"] = True
    res["exact"] = got == gold
    res["f1"] = float(res["exact"])
    if got["kind"] == gold["kind"] == "records" and not res["exact"]:
        a, b = set(got["value"]), set(gold["value"])
        res["f1"] = 2 * len(a & b) / (len(a) + len(b))
    return res


# ── reasoning check ───────────────────────────────────────────────────
def _contains(haystack, needle):
    return bool(stems(needle)) and f" {' '.join(stems(needle))} " in f" {' '.join(stems(haystack))} "


def _numbers(text):
    return {int(n) for n in re.findall(r"(?<![\w.])\d+(?![\w])", text.replace(",", ""))}


def check_reasoning(reasoning, question, plan, cat, require_lookup_values=False):
    """List the problems in the reasoning behind an already-correct plan (empty list = passes).

    It must mention every value the plan uses, and no number, quoted text or major publisher that isn't in the
    question, the plan or the lookup results. This can't judge logic, so accepted samples still need manual review.

    require_lookup_values: also demand the looked-up value (e.g. the author's name). Off by default, because a
    model writing a plan hasn't seen the catalogue: requiring the name teaches it to guess one.
    """
    problems = []
    found = resolve_lookups(plan, cat)
    flt = plan.get("filter", {})
    body = re.sub(r"(?im)(^|\s)\(?(step\s*)?1?\d[.):](?=\s)", " ", reasoning)     # drop step numbers (up to 19)
    nums, said = _numbers(body), publisher_words(body)

    used = [lk["title"] for lk in plan.get("lookups", [])] + list(flt.get("title_has", []))
    used += [flt[k] for k in TEXT_FILTERS if k in flt and not str(flt[k]).startswith("$")]
    if require_lookup_values:
        used += [str(v) for v in found.values()]
    for v in used:
        if not _contains(body, v) and not (publisher_key(v) and f" {publisher_key(v)} " in f" {said} "):
            problems.append(f"missing value: {v}")
    if "type" in flt and not TYPE_WORDS[TYPE_KEYS[flt["type"].strip().lower()]].search(body):
        problems.append(f"missing value: {flt['type']}")
    # "under 400" and 399 are the same limit
    for k, other in (("pages_min", -1), ("pages_max", 1)):
        if k in flt and not {flt[k], flt[k] + other} & nums:
            problems.append(f"missing value: {k} {flt[k]}")

    source = " \n ".join([question, *map(str, used), *map(str, found.values())])
    allowed = _numbers(source)
    for k in ("pages_min", "pages_max"):
        if k in flt:
            allowed |= {flt[k] - 1, flt[k], flt[k] + 1}
    problems += [f"unsupported number: {n}" for n in sorted(nums - allowed)]
    for q in re.findall(r"[\"“]([^\"”]+)[\"”]", body):
        if stems(q) and q.strip(" ,.") not in _FORMAT_WORDS and not _contains(source, q):
            problems.append(f"unsupported quote: {q}")
    known = f" {publisher_words(source)} "
    for key, label in cat.label["publisher"].items():
        if len(cat.by["publisher"][key]) >= 200 and len(label) > 3 and f" {key} " not in known \
                and re.search(rf"(?<!\w){re.escape(label)}(?!\w)", body):
            problems.append(f"unsupported publisher: {label}")
    return problems
