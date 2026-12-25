"""Retrieval hit rate per mode. Run: python -m eval.evaluate bm25 dense hybrid rerank"""
import json, os, sys
from rag.pipeline import build_retriever, squash

path = os.getenv("EVAL_FILE", "eval/questions.jsonl")
cases = [json.loads(l) for l in open(path, encoding="utf-8-sig") if l.strip()]
for mode in sys.argv[1:] or ["bm25"]:
    r = build_retriever(mode=mode)
    hits, rr, misses = 0, 0.0, []
    for case in cases:
        found = r.search(case["question"])
        rank = next((n for n, c in enumerate(found, 1)
                     if c.company == case["company"] and squash(case["must_contain"]) in squash(c.text)), 0)
        hits += bool(rank)
        rr += 1 / rank if rank else 0
        if not rank:
            misses.append(case["question"])
    print(f"{mode:7} hit@6={hits}/{len(cases)}  MRR={rr/len(cases):.2f}")
    for m in misses:
        print("    missed:", m)
