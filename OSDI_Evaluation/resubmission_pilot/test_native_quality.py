import unittest
from native_quality import calculate, cases, document

class QualityTests(unittest.TestCase):
    def test_arithmetic(self):
        self.assertAlmostEqual(calculate('{"expression":"(60.94-25.14)/25.14"}'),35.8/25.14)
    def test_invalid(self):
        for text in ['{"expression":"1/0"}', '{"expression":"__import__(\"os\")"}',
                     '{"expression":"2**100"}', '{"expression":"True"}',
                     '{"expression":"1e999"}', '{"expression":1}',
                     '{"expression":"1","answer":1}', '{"expression":"1","expression":"2"}',
                     '```json\n{"expression":"1"}\n```', '[]']:
            with self.subTest(text=text), self.assertRaises(Exception): calculate(text)
    def test_negative(self): self.assertEqual(calculate('{"expression":"-10/100"}'),-.1)
    def test_cases_complete(self):
        rows=cases();self.assertEqual(len(rows),16);self.assertEqual(len({r['clean'] for r in rows}),16)
        for r in rows:self.assertNotEqual(r['clean'],r['corrupt'])
    def test_document_no_answers(self):
        r={'pre_text':['before'],'post_text':['after'],'table':[['year','value'],['1','2']], 'annotation':{'answer':'SECRET'}}
        self.assertEqual(document(r),'before\nyear | value\n1 | 2\nafter')

if __name__=='__main__':unittest.main()
