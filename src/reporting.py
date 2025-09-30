from __future__ import annotations

from typing import Dict


def format_fit_report(evaluation: Dict, overall_score: int) -> str:
    strengths = "\n".join([f"- {s}" for s in evaluation.get("strengths", [])])
    weaknesses = "\n".join([f"- {w}" for w in evaluation.get("weaknesses", [])])
    questions = "\n".join([f"- {q}" for q in evaluation.get("questions", [])])
    return (
        f"Overall Fit Score: {overall_score}\n\n"
        f"Strengths:\n{strengths}\n\n"
        f"Weaknesses:\n{weaknesses}\n\n"
        f"Suggested Interview Questions:\n{questions}\n"
    )

