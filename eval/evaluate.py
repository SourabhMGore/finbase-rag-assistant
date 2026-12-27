"""Retrieval evaluation: USE_DENSE=0 python -m eval.evaluate; add --answers for Gemini checks."""
import re
import sys

from app.rag import Index, answer

CASES = [
    {"q": "What is the minimum fixed deposit amount?", "source": "sample_1.pdf", "contains": ["1,000"], "section": "Section 1"},
    {"q": "How long does a failed UPI transaction take to be reversed?", "source": "sample_2.pdf", "contains": ["T+2"], "section": "Section 2"},
    {"q": "What compensation do I get if my UPI refund is delayed?", "source": "sample_2.pdf", "contains": ["₹100"], "section": "Section 2"},
    {"q": "What is the UPI limit after resetting my PIN?", "source": "sample_2.pdf", "contains": ["5,000"]},
    {"q": "What cashback does the Neo credit card give?", "source": "sample_3.pdf", "contains": ["1.0%"]},
    {"q": "What is the savings account interest rate?", "source": "sample_4.pdf", "contains": ["%"]},
    {"q": "What is the foreclosure charge if I close my personal loan in 18 months?", "source": "sample_5.pdf", "contains": ["3%"], "section": "Section 6"},
    {"q": "How much do I pay to shut my personal loan early, after 30 months?", "source": "sample_5.pdf", "contains": ["1.5%"], "section": "Section 6.2"},
    {"q": "What is the cheque bounce fee on a personal loan?", "source": "sample_5.pdf", "contains": ["500"]},
    {"q": "Which documents are accepted for KYC?", "source": "sample_6.pdf", "contains": ["Aadhaar"]},
    {"q": "What additional interest rate do senior citizens receive on fixed deposits, and what is the penalty for premature withdrawal?", "source": "sample_1.pdf", "contains": ["0.50%", "1.00%"]},
    {"q": "My UPI payment failed but money was deducted. When will I get my refund?", "source": "sample_2.pdf", "contains": ["T+2"]},
    {"q": "What happens when a failed UPI payment is not reversed on time?", "source": "sample_2.pdf", "contains": ["₹100"]},
    {"q": "Who won the cricket world cup?", "source": None, "contains": []},
    {"q": "Does FinBase offer a 30-year home loan?", "source": None, "contains": []},
]


def main():
    index = Index()
    answerable_ranks = []
    abstained = 0
    answer_results = []
    for case in CASES:
        hits, relevance = index.search(case["q"])
        if case["source"] is None:
            abstained += int(not hits)
            retrieval_ok = not hits
            rank = 0
        else:
            needed = case["contains"]
            ranks = []
            for phrase in needed:
                ranks.append(next((n for n, chunk in enumerate(hits, 1)
                                   if chunk["source"] == case["source"] and phrase in chunk["text"]), 0))
            section = case.get("section")
            if section:
                ranks.append(next((n for n, chunk in enumerate(hits, 1)
                                   if chunk["source"] == case["source"] and section in chunk["section"]), 0))
            rank = max(ranks, default=0) if all(ranks) else 0
            answerable_ranks.append(rank)
            retrieval_ok = bool(rank)
        print(f"{'PASS' if retrieval_ok else 'FAIL'} rank={rank or '-'} relevance={relevance:.2f} | {case['q']}")

        if "--answers" in sys.argv:
            result = answer(index, case["q"], [])
            if case["source"] is None:
                answer_ok = not result["grounded"]
                answer_results.append(answer_ok)
            else:
                source_ok = any(source["source"] == case["source"] for source in result["sources"])
                content_ok = all(phrase in result["answer"] for phrase in case["contains"])
                answer_ok = result["grounded"] and source_ok and content_ok
                answer_results.append(answer_ok)
            print(f"   answer={'PASS' if answer_ok else 'FAIL'} grounded={result['grounded']} sources={len(result['sources'])}")

    n = len(answerable_ranks)
    for k in (1, 3, 5):
        print(f"Hit@{k}: {sum(0 < rank <= k for rank in answerable_ranks)}/{n}")
    mrr = sum((1 / rank) for rank in answerable_ranks if rank) / max(n, 1)
    print(f"MRR: {mrr:.3f}")
    print(f"Unsupported-question abstention: {abstained}/{len(CASES) - n}")
    if answer_results:
        print(f"Answer/source checks: {sum(answer_results)}/{len(answer_results)}")


if __name__ == "__main__":
    main()
