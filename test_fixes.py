"""Fast unit tests on a tiny in-memory catalog (no models or real CSV needed).

Run with:  python -m unittest test_fixes -v     (pytest also works)
"""
import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import library_chatbot as lc


def make_records(titles, **extra):
    base = dict(author=None, isbn=None, publisher=None, type='Book',
                pages=None, place=None, summary=None)
    return [{**base, 'id': i, 'title': t, **extra} for i, t in enumerate(titles)]


class LoadCatalogTest(unittest.TestCase):
    def test_publication_place_is_loaded_and_filterable(self):
        csv = ('Title,Author,ISBN,Publisher,Illustration,Item Type,Pages,Publication Place,,\n'
               'Optics,Hecht,\\N,Pearson,1,C,\\N,New Delhi,,\n'
               'Waves,Crawford,\\N,MIT,1,C,\\N,\\N,,\n')
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'c.csv')
            with open(path, 'w', encoding='utf-8') as f:
                f.write(csv)
            with mock.patch.object(lc, 'MAIN_CSV', path), \
                    mock.patch.object(lc, 'SUMMARY_CSV', os.path.join(d, 'none.csv')), \
                    contextlib.redirect_stdout(io.StringIO()):
                records = lc.load_catalog()
                idx = lc.SearchIndex(records)
        self.assertEqual([r['place'] for r in records], ['New Delhi', None])
        self.assertEqual([r['title'] for r in idx.filter_place('delhi')], ['Optics'])


class PageCountTest(unittest.TestCase):
    def test_parse_pages(self):
        cases = [
            (('273', None), 273), (('399p.', 'xi'), 399), (('268p.;24cm.', None), 268),
            (('xiii; 152p.', None), 152), (('xi, 180', None), 180), (('200', '137'), 200),
            ((None, 'xvii, 575 p. 45 illus., 3 illus. in color.'), 575),
            (('online resource.', '1 online resource (vii, 83 p.).'), 83),
            # not page counts: roman only, years, volumes, ranges, implausible
            ((None, 'xi'), None), (('1969', None), None), (('1969p.', None), 1969),
            (('8v.', None), None), (('792p. (v.1);  793-1720p. (v.2)', None), None),
            (('186-385', None), None), (('v.p.', None), None), (('4th', None), None),
            (('5', None), None), (('88888', None), None), ((float('nan'), None), None),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                self.assertEqual(lc.parse_pages(*args), expected)


class TypoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        titles = [f'Machine learning volume {i}' for i in range(60)]
        titles += ['Lerning in healthy organizations', 'Turing', 'Turning', 'Tuning']
        with contextlib.redirect_stdout(io.StringIO()):
            cls.idx = lc.SearchIndex(make_records(titles))

    def test_unknown_word_matches_intended_word(self):
        results = self.idx.search('machne')
        self.assertTrue(results)
        self.assertTrue(all('Machine' in r['title'] and r['_raw_score'] > 0 for r in results))

    def test_typo_present_in_catalog_does_not_win(self):
        top = self.idx.search('machne lerning', max_results=5)
        self.assertTrue(all(r['title'].startswith('Machine learning') for r in top))
        self.assertEqual(self.idx.suggest_query('machne lerning'), 'machine learning')

    def test_rare_genuine_word_is_not_corrected(self):
        self.assertIsNone(self.idx.spell_correct('turing'))
        self.assertEqual([r['title'] for r in self.idx.search('turing')], ['Turing'])

    def test_no_match(self):
        self.assertEqual(self.idx.search('zzzzzzzz'), [])


class FakeSemantic:
    """Stands in for SemanticRecommender: physics and biology are orthogonal."""
    ready = True

    def __init__(self, records):
        self.records = records
        self.model = self
        self.embeddings = self.encode([r['title'] for r in records])

    def encode(self, texts, **_):
        return np.array([[1.0, 0.0] if 'physics' in t.lower() else [0.0, 1.0]
                         for t in texts], dtype=np.float32)

    recommend_by_query = lc.SemanticRecommender.recommend_by_query


class PersonaReplTest(unittest.TestCase):
    """Drives the real main() loop with scripted input."""

    def run_chat(self, *inputs):
        records = make_records([f'Physics {i:02d}' for i in range(30)] +
                               [f'Biology {i:02d}' for i in range(30)])
        out = io.StringIO()
        reranker, expander = mock.Mock(ready=False), mock.Mock(ready=False)
        with mock.patch.object(lc, 'load_catalog', return_value=records), \
                mock.patch.object(lc, 'SemanticRecommender', FakeSemantic), \
                mock.patch.object(lc, 'CrossEncoderReranker', return_value=reranker), \
                mock.patch.object(lc, 'QueryExpander', return_value=expander), \
                mock.patch.object(lc, 'colorama_init'), \
                mock.patch('builtins.input', side_effect=[*inputs, 'quit']), \
                contextlib.redirect_stdout(out):
            lc.main()
        return out.getvalue()

    def test_needs_history_first(self):
        self.assertIn('learn your interests first', self.run_chat('recommend for me'))

    def test_recommends_unseen_books_on_searched_topic(self):
        text = self.run_chat('physics', 'recommend for me')
        shown, recommended = text.split('Recommended for you')
        titles = {f'Physics {i:02d}' for i in range(30)}
        seen = {t for t in titles if t in shown}
        new = {t for t in titles if t in recommended}
        self.assertEqual((len(seen), len(new)), (5, 5))
        self.assertFalse(seen & new)
        self.assertNotIn('Biology', recommended)

    def test_my_profile(self):
        text = self.run_chat('physics', 'more', 'my profile')
        self.assertIn('Searches: 1', text)
        self.assertIn('Books seen: 10', text)
        self.assertNotIn('Not sure what you mean', text)


if __name__ == '__main__':
    unittest.main()
