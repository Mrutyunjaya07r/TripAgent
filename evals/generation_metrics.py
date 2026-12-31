"""Faithfulness, answer relevancy, correctness and groundedness (DeepEval + Groq)."""
import json
import os

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams as P
from langchain_groq import ChatGroq


class GroqJudge(DeepEvalBaseLLM):
    def __init__(self):
        self.name = os.getenv("EVAL_MODEL", "openai/gpt-oss-120b")
        self.llm = ChatGroq(model=self.name, temperature=0, max_tokens=4000, max_retries=6)

    def load_model(self):
        return self.llm

    def generate(self, prompt: str, schema=None):
        text = str(self.llm.invoke(prompt).content)
        if schema is None:
            return text
        return schema.model_validate(json.loads(text[text.find("{"): text.rfind("}") + 1]))

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema)

    def get_model_name(self):
        return self.name


def build_metrics() -> dict:
    common = {"model": GroqJudge(), "async_mode": False, "threshold": 0.7}
    return {
        # Does the answer CONTRADICT the retrieved context?
        "faithfulness": FaithfulnessMetric(**common),
        "answer_relevancy": AnswerRelevancyMetric(**common),
        "correctness": GEval(
            name="Correctness",
            criteria="The actual output states the same facts as the expected output. "
                     "Penalize wrong or missing facts, not wording or citations.",
            evaluation_params=[P.INPUT, P.ACTUAL_OUTPUT, P.EXPECTED_OUTPUT],
            **common,
        ),
        # Stricter than faithfulness: unsupported additions fail too.
        "groundedness": GEval(
            name="Groundedness",
            criteria="Every factual claim in the actual output is directly supported by the "
                     "retrieval context. Penalize claims that are absent from it, even if true. "
                     "Saying the information is not available counts as grounded.",
            evaluation_params=[P.ACTUAL_OUTPUT, P.RETRIEVAL_CONTEXT],
            **common,
        ),
    }


def generation_scores(metrics: dict, question: str, answer: str, expected: str, contexts: list[str]) -> dict:
    case = LLMTestCase(
        input=question,
        actual_output=answer,
        expected_output=expected,
        retrieval_context=contexts or ["No matching content found."],
    )
    scores = {}
    for name, metric in metrics.items():
        try:
            metric.measure(case)
            scores[name] = metric.score
        except Exception as exc:  # one failed judge call must not stop the run
            print(f"  {name} failed: {type(exc).__name__}: {exc}")
            scores[name] = None
    return scores
