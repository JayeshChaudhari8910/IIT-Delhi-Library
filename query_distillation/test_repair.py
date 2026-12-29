"""python -m unittest test_repair      (no GPU, no catalogue file)"""
import unittest

from catalog import Catalog
from repair import _one_slip, repair


def book(title, author="", publisher="", place="", pages=100):
    return {"title": title, "author": author, "publisher": publisher, "place": place, "type": "Book", "pages": pages}


CAT = Catalog([book(f"Psychology {i}", "Sherwood, Thomas", "Springer", "Dordrecht") for i in range(60)]
              + [book("Fudamentals of data structures", "Horowitz, Ellis"), book("Fundamentals of data structures"),
                 book("Psykrology basics")])


def fixed(flt, question="", **rest):
    return repair({"filter": flt, "op": "list", **rest}, question, CAT)["filter"]


class Repair(unittest.TestCase):
    def test_author_order(self):
        self.assertEqual(fixed({"author": "Thomas Sherwood"}), {"author": "Sherwood, Thomas"})
        for name in ("Sherwood, Thomas", "Nobody Known", "$a"):
            self.assertEqual(fixed({"author": name}), {"author": name})

    def test_topic_typos(self):
        for typo in ("psychoogy", "pscyhology", "psychologyy"):
            self.assertEqual(fixed({"title_has": [typo]}), {"title_has": ["psychology"]})
        for word in ("Psychology", "laser", "psykrology"):        # right, unknown, and rare but two slips away
            self.assertEqual(fixed({"title_has": [word]}), {"title_has": [word]})

    def test_the_users_own_title_wins(self):
        def title(question):
            plan = {"lookups": [{"id": "a", "title": "Fundamentals of data structures", "field": "author"}]}
            return repair(plan, question, CAT)["lookups"][0]["title"]
        self.assertEqual(title('Other titles by the author of "Fudamentals of data structures"'),
                         "Fudamentals of data structures")
        self.assertEqual(title('Same author as "Fundamentls of data structures"'), "Fundamentals of data structures")

    def test_place_and_type(self):
        self.assertEqual(fixed({"title_has": ["laser"], "publisher": "Dordrecht"}), {"title_has": ["laser"], "place": "Dordrecht"})
        self.assertEqual(fixed({"publisher": "Springer"}), {"publisher": "Springer"})
        self.assertEqual(fixed({"title_has": ["laser"], "type": "Work"}), {"title_has": ["laser"]})
        self.assertEqual(fixed({"title_has": ["laser"], "type": "EBook"}), {"title_has": ["laser"], "type": "EBook"})

    def test_a_type_the_question_names_is_added(self):
        for q, flt, want in (("journals on physics", {"title_has": ["physics"]}, "Journal"),
                             ("books on physics", {"title_has": ["physics"]}, None),
                             ("books on thesis writing", {"title_has": ["thesis writing"]}, None),
                             ('same author as "Journals of Pepys"', {"author": "$a"}, None),
                             ("theses or journals on physics", {"title_has": ["physics"]}, None),
                             ("ebooks on physics", {"title_has": ["physics"], "type": "Book"}, "Book")):
            self.assertEqual(fixed(flt, q).get("type"), want, q)

    def test_count_needs_a_question_about_a_number(self):
        plan = {"filter": {"title_has": ["laser"]}, "op": "count"}
        for q, op in (("laser", "list"), ("How many books on laser?", "count"), ("Number of titles about laser", "count")):
            self.assertEqual(repair(plan, q, CAT)["op"], op)

    def test_input_is_untouched_and_junk_is_left_alone(self):
        plan = {"filter": {"author": "Thomas Sherwood"}, "op": "list"}
        repair(plan, "", CAT)
        self.assertEqual(plan["filter"]["author"], "Thomas Sherwood")
        for junk in (None, [], {"filter": 3}, {"lookups": "x"}, {"lookups": [1], "filter": {"title_has": [None], "type": 4}}):
            self.assertEqual(repair(junk, "", CAT), junk)

    def test_one_slip(self):
        for a, b in (("ab", "ba"), ("abc", "ac"), ("ac", "abc"), ("abc", "abd"), ("xaby", "xbay")):
            self.assertTrue(_one_slip(a, b), (a, b))
        for a, b in (("abc", "abc"), ("abc", "cba"), ("abcd", "badc"), ("abc", "a")):
            self.assertFalse(_one_slip(a, b), (a, b))


if __name__ == "__main__":
    unittest.main()
