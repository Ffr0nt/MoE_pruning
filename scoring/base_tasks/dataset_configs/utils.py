import math
import re

class NumberMatch:
    name = "number_match"
    _NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

    def __init__(self, epsilon: float = 1e-2):
        self.epsilon = epsilon

    @staticmethod
    def _extract_number(text: str) -> float | None:
        cleaned = str(text).replace("%", "").replace("$", "").replace(",", "").strip()
        matches = NumberMatch._NUMBER_RE.findall(cleaned)
        if not matches:
            return None
        return float(matches[-1])

    def _match_single(self, prediction: str, reference: str) -> float:
        pred_num = self._extract_number(prediction)
        gold_num = self._extract_number(reference)

        if pred_num is None or gold_num is None:
            return 0.0

        a_star = abs(pred_num)
        a = abs(gold_num)

        if a < self.epsilon:
            return 1.0 if a_star < self.epsilon else 0.0
        if a_star < self.epsilon:
            return 0.0

        ratio = a_star / a
        try:
            q = ratio * 10 ** (-math.floor(math.log10(ratio)))
        except (ValueError, OverflowError):
            return 0.0
        if q > 5:
            q *= 0.1
        return 1.0 if abs(q - 1) < self.epsilon else 0.0

    def compute(self, prediction: str, references: list[str], **kwargs) -> float:
        return max(self._match_single(prediction, ref) for ref in references)

_METRIC = NumberMatch(epsilon=1e-2)

def doc_to_text(doc) -> str:
    return (
        "You are an expert in retrieval-based question answering. Using only the information "
        "provided in the context below, think step by step, and then answer the question.\n\n"
        f"Context: {doc['context']}\n\n"
        f"Question: {doc['question']}\n\n"
        "Your answer should be a single number.\n"
        "End your response in the exact format: 'Answer: <your final answer>'.\n"
    )

def doc_to_target(doc) -> str:
    return str(doc.get("program_answer") or "")

def process_results(doc, results):
    pred = results[0]
    gold = doc_to_target(doc)
    score = _METRIC.compute(prediction=pred, references=[gold])
    # ключ должен совпадать с metric_list.metric
    return {"number_match": score}