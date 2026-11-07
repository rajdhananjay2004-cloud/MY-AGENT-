import unittest

from groq_agent import Chunk, retrieve, split_into_chunks


class RetrievalTests(unittest.TestCase):
    def test_split_into_chunks_covers_text(self):
        text = "word " * 700

        chunks = split_into_chunks(text)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 1200 for chunk in chunks))
        self.assertIn("word", chunks[0])
        self.assertIn("word", chunks[-1])

    def test_retrieve_ranks_relevant_document_first(self):
        chunks = [
            Chunk("manual.md", "The device warranty lasts for two years."),
            Chunk("menu.txt", "The cafe serves tea and pastries."),
        ]

        matches = retrieve("How long is the device warranty?", chunks)

        self.assertTrue(matches)
        self.assertEqual(matches[0][0].source, "manual.md")

    def test_retrieve_returns_no_result_for_unmatched_question(self):
        chunks = [Chunk("manual.md", "The device warranty lasts for two years.")]

        self.assertEqual(retrieve("What is the cafe menu?", chunks), [])


if __name__ == "__main__":
    unittest.main()
