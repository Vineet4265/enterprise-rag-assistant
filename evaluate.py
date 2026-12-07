"""Measures retrieval hit rate: does the correct document appear in the top-k results?

Create test_questions.json like:
[
  {"question": "How many days of paid leave do new employees get?", "expected_source": "hr_policy.pdf"},
  {"question": "What is the password policy?", "expected_source": "it_security_sop.pdf"}
]
Run:  python evaluate.py
"""
import json

import rag

with open("test_questions.json", encoding="utf-8") as f:
    tests = json.load(f)

hits_found = 0
for t in tests:
    results = rag.retrieve(t["question"])
    sources = [r["source"] for r in results]
    ok = t["expected_source"] in sources
    hits_found += ok
    print(("PASS" if ok else "FAIL"), "|", t["question"], "->", sources)

print(f"\nHit rate @ {rag.TOP_K}: {hits_found}/{len(tests)} = {hits_found / len(tests):.0%}")
