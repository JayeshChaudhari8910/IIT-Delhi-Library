"""
Route first: simple commands and ISBNs are handled by regex, everything else goes to the model.

    python router.py messages.txt        # one real chat message per line: share and speed of the regex path
"""
import re
import sys
import time

COMMANDS = {
    "help": r"help|commands|what can you do|features|how to use|\?",
    "more": r"more|show more|next|next page|continue",
    "reset": r"clear|reset|start over|new search|clear filters",
    "greeting": r"hi|hello|hey|namaste|greetings",
    "quit": r"quit|exit|bye|goodbye|close",
    "stats": r"stats|statistics",
    "evaluate": r"evaluate|eval|benchmark",
    "profile": r"my profile|my interests?|show profile|profile",
    "recommend_me": r"recommend for me|for me|what should i read|books? for me",
}
_COMMANDS = [(name, re.compile(rf"\s*(?:{p})\s*[.!]*\s*", re.I)) for name, p in COMMANDS.items()]
_ISBN = re.compile(r"\s*(?:isbn(?:-1[03])?\s*[:\-]?\s*)?((?:97[89][\s-]?)?(?:\d[\s-]?){9}[\dXx])\s*", re.I)


def route(message):
    """('command', name) | ('isbn', digits) | ('model', message)"""
    for name, pattern in _COMMANDS:
        if pattern.fullmatch(message):
            return "command", name
    m = _ISBN.fullmatch(message)
    if m:
        return "isbn", re.sub(r"[\s-]", "", m.group(1)).upper()
    return "model", message.strip()


def report(messages):
    t0 = time.perf_counter()
    paths = [route(m)[0] for m in messages]
    micros = (time.perf_counter() - t0) / len(messages) * 1e6
    for p in ("command", "isbn", "model"):
        print(f"{p:8} {paths.count(p):6}  {paths.count(p) / len(paths):6.1%}")
    print(f"routing time: {micros:.1f} µs per message")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as f:
        lines = [x for x in f if x.strip()]
    if not lines:
        raise SystemExit("no messages in that file")
    report(lines)
