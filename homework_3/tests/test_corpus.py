import unittest
import tempfile
from pathlib import Path
import fitz
from app.corpus.build import normalize, extract, make_chunks, validate


class CorpusTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize('Ａ  B\n  C\u00ad'), 'A B\nC')

    def test_pdf(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'sample.pdf'
            with fitz.open() as doc:
                for text in ('1. Analysis\nTest document.', 'Additional evidence.'):
                    doc.new_page().insert_text((72,72), text)
                doc.save(path)
            meta, pages = extract(path, {'doc_id':'fixture'})
            self.assertEqual(meta['pdf_page_count'], 2)
            self.assertEqual(len(meta['sha256']), 64)
            self.assertEqual(pages[1]['pdf_page'], 2)
            children, parents = make_chunks(pages, 12, 3, 30)
            validate(pages, children, parents)
            self.assertTrue(all(c['parent_id'] for c in children))

    def test_overlap_and_offsets(self):
        pages = [{'doc_id':'fixture','pdf_page':1,'text':'word '*500}]
        children, parents = make_chunks(pages, 100, 20, 400)
        validate(pages, children, parents)
        self.assertGreater(len(children), len(parents))
        self.assertEqual((children,parents), make_chunks(pages,100,20,400))
        self.assertTrue(all(len(c['text'])<=100 for c in children))

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            make_chunks([], 100, 100)

if __name__ == '__main__':
    unittest.main()
