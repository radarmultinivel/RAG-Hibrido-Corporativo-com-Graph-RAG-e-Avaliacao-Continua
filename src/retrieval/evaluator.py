# Desenvolvido por L. A. Leandro Sao Jose dos Campos - SP - 27/05/2026

import logging
import os
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


RAGAS_AVAILABLE = False
try:
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy
    from datasets import Dataset

    RAGAS_AVAILABLE = True
except ImportError:
    logger.warning(
        "Ragas não está instalado. A avaliação de fidelidade será simulada. "
        "Instale com: pip install ragas datasets"
    )


FAITHFULNESS_THRESHOLD = float(
    os.getenv("FAITHFULNESS_THRESHOLD", "0.7")
)


class EvaluationReport:
    def __init__(
        self,
        faithfulness_score: float,
        answer_relevance: float,
        passed: bool,
        question: str,
        answer: str,
        contexts: list[str],
    ):
        self.faithfulness_score = faithfulness_score
        self.answer_relevance = answer_relevance
        self.passed = passed
        self.question = question
        self.answer = answer
        self.contexts = contexts

    def to_dict(self) -> dict[str, Any]:
        return {
            "faithfulness_score": round(self.faithfulness_score, 4),
            "answer_relevance": round(self.answer_relevance, 4),
            "passed": self.passed,
            "threshold": FAITHFULNESS_THRESHOLD,
            "question": self.question,
            "answer_preview": self.answer[:200],
            "num_contexts": len(self.contexts),
        }

    def __repr__(self) -> str:
        status = "APROVADO" if self.passed else "REPROVADO"
        return (
            f"[AUDITORIA] Faithfulness: {self.faithfulness_score:.4f} | "
            f"Relevância: {self.answer_relevance:.4f} | "
            f"Status: {status}"
        )


class Evaluator:
    def __init__(self, faithfulness_threshold: float = FAITHFULNESS_THRESHOLD):
        self.threshold = faithfulness_threshold

    def evaluate(
        self,
        question: str,
        answer: str,
        contexts: list[str],
    ) -> EvaluationReport:
        if not answer or not contexts:
            return EvaluationReport(
                faithfulness_score=0.0,
                answer_relevance=0.0,
                passed=False,
                question=question,
                answer=answer or "[resposta vazia]",
                contexts=contexts,
            )

        if RAGAS_AVAILABLE:
            return self._evaluate_ragas(question, answer, contexts)
        return self._evaluate_simulated(question, answer, contexts)

    def _evaluate_ragas(
        self,
        question: str,
        answer: str,
        contexts: list[str],
    ) -> EvaluationReport:
        try:
            data = Dataset.from_list([
                {
                    "question": question,
                    "answer": answer,
                    "contexts": contexts,
                }
            ])
            result = evaluate(
                data,
                metrics=[faithfulness, answer_relevancy],
            )

            faith_val = result.get("faithfulness", 0.0)
            if isinstance(faith_val, (list, np.ndarray)):
                faith_val = float(faith_val[0]) if len(faith_val) > 0 else 0.0
            rel_val = result.get("answer_relevancy", 0.0)
            if isinstance(rel_val, (list, np.ndarray)):
                rel_val = float(rel_val[0]) if len(rel_val) > 0 else 0.0

            passed = faith_val >= self.threshold
            return EvaluationReport(
                faithfulness_score=float(faith_val),
                answer_relevance=float(rel_val),
                passed=passed,
                question=question,
                answer=answer,
                contexts=contexts,
            )
        except Exception as e:
            logger.error(f"Erro ao executar Ragas: {e}")
            return self._evaluate_simulated(question, answer, contexts)

    def _evaluate_simulated(
        self,
        question: str,
        answer: str,
        contexts: list[str],
    ) -> EvaluationReport:
        q_words = set(question.lower().split())
        a_words = set(answer.lower().split())
        context_text = " ".join(contexts).lower()
        c_words = set(context_text.split())

        overlap_a_c = len(a_words & c_words) / max(len(a_words), 1)
        overlap_q_c = len(q_words & c_words) / max(len(q_words), 1)

        faithfulness_score = round(overlap_a_c * 0.85 + overlap_q_c * 0.15, 4)
        answer_relevance = round(overlap_q_c, 4)

        passed = faithfulness_score >= self.threshold
        return EvaluationReport(
            faithfulness_score=faithfulness_score,
            answer_relevance=answer_relevance,
            passed=passed,
            question=question,
            answer=answer,
            contexts=contexts,
        )


def audit_response(
    question: str,
    answer: str,
    contexts: list[str],
    evaluator: Evaluator | None = None,
) -> EvaluationReport:
    if evaluator is None:
        evaluator = Evaluator()
    report = evaluator.evaluate(question, answer, contexts)
    logger.info(str(report))
    if not report.passed:
        logger.warning(
            f"ALERTA DE AUDITORIA: Faithfulness ({report.faithfulness_score:.4f}) "
            f"abaixo do threshold ({FAITHFULNESS_THRESHOLD}). "
            "Possível alucinação detectada!"
        )
    return report
