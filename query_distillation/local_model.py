"""
The student model on this computer, through Ollama: question -> checked query plan.

    python local_model.py "Books on heat transfer under 400 pages, not from Springer"

If the plan can't be run, ask() raises PlanError and the caller falls back to ordinary search. Asking the model again
was tried on the test questions: it gave plans that ran but were wrong (0 of 4 right), which is worse than no plan.
"""
import json
import sys
import urllib.error
import urllib.request

from plans import PlanError, execute, parse_plan
from repair import repair

HOST = "http://127.0.0.1:11434"        # not "localhost": on Windows that can add 2 s per call
MODEL = "query-c-q4"


class ModelUnavailable(RuntimeError):
    """Ollama isn't running, or the model isn't installed."""


def generate(prompt, model=MODEL, max_tokens=300, timeout=120):
    options = {"temperature": 0.0, "num_predict": max_tokens, "num_ctx": 1024}
    body = {"model": model, "prompt": prompt, "stream": False, "format": "json", "options": options, "keep_alive": "30m"}
    req = urllib.request.Request(HOST + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read()).get("response", "")
    except (urllib.error.URLError, OSError) as e:
        raise ModelUnavailable(str(e)) from e


def installed(model=MODEL):
    """True if Ollama is running and has the model."""
    try:
        with urllib.request.urlopen(HOST + "/api/tags", timeout=3) as r:
            names = [m["name"] for m in json.loads(r.read())["models"]]
    except (urllib.error.URLError, OSError, ValueError, KeyError):
        return False
    return model in names or model + ":latest" in names


def warm_up(model=MODEL):
    """Load the model (up to a minute after a restart), so the first question is quick."""
    generate("[answer] hello", model, max_tokens=1, timeout=300)


def ask(question, cat, model=MODEL, ask_model=generate):
    """(plan, answer). Raises PlanError if the plan can't be run, ModelUnavailable if there is no model."""
    plan = repair(parse_plan(ask_model("[answer] " + question, model)), question, cat)
    return plan, execute(plan, cat)


if __name__ == "__main__":
    from catalog import Catalog
    catalogue = Catalog.load()
    plan, answer = ask(" ".join(sys.argv[1:]), catalogue)
    print(json.dumps(plan, ensure_ascii=False))
    if answer["kind"] == "records":
        for i in answer["value"][:10]:
            r = catalogue.records[i]
            print(f"- {r['title']} | {r['author']} | {r['publisher']} | {r['pages'] or '?'} pages")
        print(len(answer["value"]), "records")
    else:
        print(answer["value"])
