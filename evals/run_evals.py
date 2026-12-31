"""Run: python -m evals.run_evals [--retrieval-only] [--ingest FILE ...]"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from rag_pipeline import hybrid_search, ingest_file

HERE = Path(__file__).parent
# The run fails (exit code 1) if an average drops below these.
THRESHOLDS = {"recall@5": 0.8, "mrr": 0.7, "faithfulness": 0.8,
              "answer_relevancy": 0.7, "correctness": 0.7, "groundedness": 0.8}


def run_agent(question: str) -> tuple[str, list[str]]:
    """Return the answer plus the context the agent actually retrieved."""
    from rag_agent import document_agent

    result = document_agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"recursion_limit": 8},
    )
    contexts = [str(m.content) for m in result["messages"] if m.type == "tool"]
    return str(result["messages"][-1].content), contexts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=HERE / "golden.json", type=Path)
    parser.add_argument("--ingest", nargs="*", default=[], type=Path)
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    for path in args.ingest:
        print(ingest_file(path.name, path.read_bytes()))
    if args.ingest:
        time.sleep(15)  # Pinecone takes a moment to make new records searchable

    if not args.retrieval_only:
        from evals.generation_metrics import build_metrics, generation_scores
        metrics = build_metrics()
    from evals.retrieval_metrics import retrieval_scores

    rows = []
    for case in json.loads(args.dataset.read_text(encoding="utf-8")):
        print("Evaluating:", case["question"])
        row = {"question": case["question"]}
        row.update(retrieval_scores(hybrid_search(case["question"], top_k=5), case["relevant"]))
        if not args.retrieval_only:
            try:
                answer, contexts = run_agent(case["question"])
                row.update(answer=answer, **generation_scores(
                    metrics, case["question"], answer, case["expected_answer"], contexts))
            except Exception as exc:
                print(f"  agent failed: {exc}")
        rows.append(row)

    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(HERE / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print("\nAverages")
    failed = []
    for name in columns:
        if name in ("question", "answer"):
            continue
        values = [row[name] for row in rows if row.get(name) is not None]
        missing = len(rows) - len(values)
        average = sum(values) / len(values) if values else 0.0
        print(f"  {name:18} {average:.3f}" + (f"  ({missing} not scored)" if missing else ""))
        if name in THRESHOLDS and (average < THRESHOLDS[name] or missing):
            failed.append(name)
    if failed:
        print("Below threshold or incomplete:", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
