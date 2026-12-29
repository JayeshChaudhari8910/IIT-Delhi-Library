"""
Connects the student model to the chatbots (library_chatbot.py and agent.py).

    a = PlanAnswerer(records)
    reply = a.answer("How many books on heat transfer are from Springer?")

reply is None when the chatbot should handle the message as before:
  - commands, ISBNs, follow-ups ("only journals") and "similar to ..." / "recommend ...": the model never saw these
  - the model isn't available, or its plan can't be run
  - nothing matched a list request: ordinary search is more forgiving
  - a count of everything ('total books in library'): the chatbot's own statistics answer it
Otherwise it is a Reply:
  search    a plain topic, spelling corrected: use the ranked search, which orders results by relevance
  author    a name without first name or comma ('Knuth'): use the author search, which also finds 'Knuth, Donald E.'
  text      one line to show: the answer, or what was understood
  results   catalogue records to page through (may be empty)
"""
import re
import threading
from dataclasses import dataclass, field

import local_model
from catalog import Catalog, norm, stem, words
from plans import PlanError
from router import route

_KEEP_REGEX = re.compile(r"\s*(?:(?:show |list )?(?:me )?(?:only|just)\b|filter|narrow|refine|publisher\s*[: ]|similar to|"
                         r"(?:books?|more) like\b|recommend|suggest|based on my|who am i|test retrieval|"
                         r"(?:(?:show|list|all|get|find)\s+)*(?:me\s+)?(?:all\s+)?(?:the\s+)?"
                         r"(?:books?|journals?|thes[ie]s|e-?books?|reference|cds?|dvds?|hindi books?|bound volumes?)"
                         r"(?:\s+only)?\s*$)", re.I)

_EVERYTHING = {"book", "title", "record", "item", "library", "catalogue", "catalog", "collection"}


@dataclass
class Reply:
    text: str = ""
    results: list = field(default_factory=list)
    search: str = ""
    author: str = ""
    plan: dict = None


def describe(plan):
    """What was understood, in words: 'books · "heat transfer" · Springer · at most 399 pages'."""
    f, titles = plan.get("filter", {}), {lk["id"]: lk for lk in plan.get("lookups", [])}

    def value(v):
        return f'the {titles[v[1:]]["field"]} of "{titles[v[1:]]["title"]}"' if v.startswith("$") else v
    parts = [f["type"]] if "type" in f else []
    parts += [f'"{x}"' for x in f.get("title_has", [])]
    for key, label in (("author", "by "), ("publisher", "published by "), ("place", "published in "),
                       ("not_author", "not by "), ("not_publisher", "not published by ")):
        if key in f:
            parts.append(label + value(f[key]))
    if "pages_min" in f:
        parts.append(f"at least {f['pages_min']} pages")
    if "pages_max" in f:
        parts.append(f"at most {f['pages_max']} pages")
    if f.get("exclude_lookup_title"):
        parts.append("other than that title")
    return " · ".join(parts)


class PlanAnswerer:
    def __init__(self, records, ask=local_model.ask):
        self.cat = Catalog(records)
        self.ask = ask
        self.available = True

    def handles(self, text):
        return self.available and route(text)[0] == "model" and not _KEEP_REGEX.match(text)

    def answer(self, text):
        if not self.handles(text):
            return None
        try:
            plan, got = self.ask(text, self.cat)
        except PlanError:
            return None
        except local_model.ModelUnavailable:
            self.available = False          # don't wait for it again on every message
            return None
        op, flt = plan["op"], plan.get("filter", {})
        if op == "list" and set(flt) == {"title_has"}:
            return Reply(search=" ".join(flt["title_has"]), plan=plan)
        if op == "count" and set(flt) <= {"title_has", "type"} and flt.get("title_has") and \
                {stem(w) for x in flt["title_has"] for w in words(x)} <= {stem(w) for w in _EVERYTHING}:
            return None
        if op == "list" and {k for k in flt if (k, flt[k]) != ("type", "Book")} == {"author"} \
                and not flt["author"].startswith("$") and "," not in flt["author"]:
            return Reply(author=flt["author"], plan=plan)
        return self._reply(plan, op, got["value"])

    def _reply(self, plan, op, value):
        what, rec = describe(plan), self.cat.records
        if op == "compare":
            pick = next(lk["title"] for lk in plan["lookups"] if self._same(lk["title"], value))
            pages = {lk["title"]: self.cat.records[next(i for i in self.cat.with_title(lk["title"]) if rec[i]["pages"])]["pages"]
                     for lk in plan["lookups"]}
            sizes = ", ".join(f'"{t}" has {n}' for t, n in pages.items())
            return Reply(f'"{pick}" is {plan["want"]} (pages: {sizes}).', plan=plan)
        if op == "count":
            return Reply(f"{value:,} match{'es' if value == 1 else ''}: {what}", plan=plan)
        if not value:
            return None if op == "list" else Reply(f"Nothing in the catalogue matches: {what}", plan=plan)
        if op == "top_publisher":
            names = " and ".join(self.cat.label["publisher"].get(p, p) for p in value)
            return Reply(f"{names} — most titles for: {what}", plan=plan)
        label = {"list": "", "shortest": "Shortest: ", "longest": "Longest: "}[op]
        return Reply(label + what, [rec[i] for i in value], plan=plan)

    @staticmethod
    def _same(title, normalised):
        return norm(title) == normalised


def connect(records):
    """A PlanAnswerer with its model loading in the background, or None if Ollama or the model is missing."""
    if not local_model.installed():
        return None

    def load():
        try:
            local_model.warm_up()
        except local_model.ModelUnavailable:
            pass                            # answer() finds out by itself
    threading.Thread(target=load, daemon=True).start()
    return PlanAnswerer(records)
