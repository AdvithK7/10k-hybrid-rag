import json, unittest, urllib.error
from rag.chunking import Chunk
from rag.llm import call_claude
from rag.pipeline import answer
from rag.retrieval import Retriever

CHUNKS = [Chunk("APPLE-2022-p1-0", "APPLE", 2022, 1, "Item 7", "Total net sales were $100.")]

def fake(quote):
    return lambda *_: json.dumps({"status": "answered", "answer": "$100", "confidence": "high",
        "citations": [{"chunk_id": "APPLE-2022-p1-0", "quote": quote}]})

class Core(unittest.TestCase):
    def setUp(self):
        self.r = Retriever(CHUNKS, "bm25")

    def test_real_quote_is_accepted(self):
        out = answer("Apple net sales?", self.r, fake("net sales were $100"))
        self.assertEqual((out.status, out.citations[0].page), ("answered", 1))

    def test_invented_quote_is_refused(self):
        out = answer("Apple net sales?", self.r, fake("net sales were $999"))
        self.assertEqual(out.status, "insufficient_context")

    def test_retries_then_succeeds(self):
        calls = []
        def post(body):
            calls.append(1)
            if len(calls) < 3:
                raise urllib.error.URLError("down")
            return {"stop_reason": "end_turn", "content": [{"type": "text", "text": "{}"}]}
        self.assertEqual(call_claude("s", "u", {}, post=post, sleep=lambda s: None), "{}")
        self.assertEqual(len(calls), 3)

if __name__ == "__main__":
    unittest.main()
