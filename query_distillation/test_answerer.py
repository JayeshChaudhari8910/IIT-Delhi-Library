"""python -m unittest test_answerer      (no model, no catalogue file)"""
import unittest

import local_model
from answerer import PlanAnswerer
from plans import PlanError, execute


def book(title, author="", publisher="", pages=100):
    return {"title": title, "author": author, "publisher": publisher, "place": "", "type": "Book", "pages": pages}


BOOKS = [book("Heat transfer", "Holman, Jack", "Springer", 300), book("Heat transfer basics", "Holman, Jack", "Springer", 90),
         book("Laser physics", "Rao, Uma", "Elsevier", 500)]


def answerer(plan):
    """PlanAnswerer whose model always gives this plan (or raises it, if it is an error)."""
    asked = []

    def ask(question, cat):
        asked.append(question)
        if isinstance(plan, Exception):
            raise plan
        return plan, execute(plan, cat)
    a = PlanAnswerer(BOOKS, ask)
    a.asked = asked
    return a


class Answerer(unittest.TestCase):
    def test_the_regex_keeps_commands_and_follow_ups(self):
        a = answerer({"filter": {"type": "Book"}, "op": "list"})
        for text in ("help", "more", "reset", "0262033844", "only journals", "just books", "books only", "show journals",
                     "filter by Springer", "narrow to theses", "publisher: Springer", "similar to Laser physics",
                     "recommend books on lasers", "recommend for me", "stats", "evaluate"):
            self.assertIsNone(a.answer(text), text)
        self.assertEqual(a.asked, [])
        for text in ("How many books are there on lasers?", "books by Holman, Jack", "machine learning", "show books on lasers"):
            self.assertTrue(a.handles(text), text)

    def test_plain_topic_goes_to_ranked_search(self):
        r = answerer({"filter": {"title_has": ["heat transfer"]}, "op": "list"}).answer("heat trasnfer")
        self.assertEqual((r.search, r.results), ("heat transfer", []))

    def test_surname_goes_to_author_search(self):
        self.assertEqual(answerer({"filter": {"author": "Rao"}, "op": "list"}).answer("books by Rao").author, "Rao")
        self.assertEqual(answerer({"filter": {"type": "Book", "author": "Rao"}, "op": "list"}).answer("books by Rao").author, "Rao")
        r = answerer({"filter": {"author": "Rao, Uma"}, "op": "list"}).answer("books by Rao, Uma")
        self.assertEqual((r.author, len(r.results)), ("", 1))

    def test_answers(self):
        r = answerer({"filter": {"publisher": "Springer", "pages_max": 299}, "op": "list"}).answer("q")
        self.assertEqual([b["title"] for b in r.results], ["Heat transfer basics"])
        self.assertEqual(r.text, "published by Springer · at most 299 pages")
        r = answerer({"filter": {"title_has": ["heat"]}, "op": "count"}).answer("how many")
        self.assertEqual((r.text, r.results), ('2 match: "heat"', []))
        r = answerer({"filter": {"title_has": ["heat"]}, "op": "top_publisher"}).answer("q")
        self.assertTrue(r.text.startswith("Springer — "))
        r = answerer({"filter": {"title_has": ["heat"]}, "op": "longest"}).answer("q")
        self.assertEqual((r.text, r.results[0]["pages"]), ('Longest: "heat"', 300))

    def test_lookups(self):
        r = answerer({"lookups": [{"id": "a", "title": "Heat Transfer", "field": "author"}],
                      "filter": {"author": "$a", "exclude_lookup_title": True}, "op": "list"}).answer("q")
        self.assertEqual([b["title"] for b in r.results], ["Heat transfer basics"])
        self.assertIn('by the author of "Heat Transfer"', r.text)
        r = answerer({"lookups": [{"id": "a", "title": "Heat transfer", "field": "pages"},
                                  {"id": "b", "title": "Laser physics", "field": "pages"}],
                      "op": "compare", "want": "shorter"}).answer("q")
        self.assertEqual(r.text, '"Heat transfer" is shorter (pages: "Heat transfer" has 300, "Laser physics" has 500).')

    def test_counting_everything_is_left_to_the_statistics(self):
        self.assertIsNone(answerer({"filter": {"title_has": ["book"]}, "op": "count"}).answer("total books in library"))
        self.assertIsNotNone(answerer({"filter": {"title_has": ["library science"]}, "op": "count"}).answer("how many on library science"))

    def test_nothing_found(self):
        self.assertIsNone(answerer({"filter": {"author": "Nobody, N"}, "op": "list"}).answer("q"))
        for op in ("longest", "top_publisher"):
            r = answerer({"filter": {"author": "Nobody, N"}, "op": op}).answer("q")
            self.assertIn("Nothing in the catalogue", r.text)
        self.assertTrue(answerer({"filter": {"author": "Nobody, N"}, "op": "count"}).answer("q").text.startswith("0 match"))

    def test_failures_fall_back(self):
        self.assertIsNone(answerer(PlanError("bad")).answer("q"))
        a = answerer(local_model.ModelUnavailable("off"))
        self.assertIsNone(a.answer("q"))
        self.assertIsNone(a.answer("q again"))
        self.assertEqual(len(a.asked), 1)           # not asked again once it is known to be off


if __name__ == "__main__":
    unittest.main()
