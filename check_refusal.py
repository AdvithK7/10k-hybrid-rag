from rag.pipeline import answer, build_retriever

r = build_retriever(mode="dense")
tests = [
    ("What were Apple's total net sales in fiscal 2022?", "answered"),
    ("How many people did Microsoft employ as of June 2023?", "answered"),
    ("What were AWS segment sales for Amazon?", "answered"),
    ("What was Tesla's revenue in 2022?", "insufficient_context"),
    ("What will Apple's revenue be in 2030?", "insufficient_context"),
    ("What is Microsoft's share price today?", "insufficient_context"),
]
correct = 0
for q, expected in tests:
    out = answer(q, r)
    correct += out.status == expected
    print(f"{'PASS' if out.status == expected else 'FAIL'} | {q}\n     {out.answer}")
print(f"{correct}/{len(tests)} correct")