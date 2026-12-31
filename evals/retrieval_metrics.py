"""Precision@k, Recall@k, MRR and nDCG@k with binary relevance.

A chunk is relevant when it contains one of the golden "evidence" phrases.
"""
import math


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def matches(hit: dict, item: dict) -> bool:
    same_source = item.get("source") in (None, hit["source"])
    return same_source and _norm(item["evidence"]) in _norm(hit["chunk_text"])


def retrieval_scores(hits: list[dict], relevant: list[dict], ks=(1, 3, 5)) -> dict:
    found = [{i for i, item in enumerate(relevant) if matches(h, item)} for h in hits]

    # Gain is 1 only when a chunk covers NEW evidence, so overlapping chunks
    # cannot push nDCG above 1.
    seen, gains = set(), []
    for covered in found:
        gains.append(1 if covered - seen else 0)
        seen |= covered

    first = next((rank for rank, c in enumerate(found, 1) if c), None)
    scores = {"mrr": 1 / first if first else 0.0}
    for k in ks:
        top = found[:k]
        dcg = sum(g / math.log2(r + 1) for r, g in enumerate(gains[:k], 1))
        ideal = sum(1 / math.log2(r + 1) for r in range(1, min(len(relevant), k) + 1))
        scores[f"precision@{k}"] = sum(bool(c) for c in top) / k
        scores[f"recall@{k}"] = len(set().union(*top)) / len(relevant)
        scores[f"ndcg@{k}"] = dcg / ideal
    return scores
