"""
System resource tracking (psutil) and standardized RAG evaluation metrics.
"""

from __future__ import annotations

import os
from typing import Dict, List

import psutil


def get_process_memory_mb() -> float:
    """Return RSS memory used by the current Python process in MB."""
    proc = psutil.Process(os.getpid())
    return proc.memory_info().rss / (1024 * 1024)


def get_ollama_memory_mb() -> float:
    """Return combined RSS memory (MB) across any running ollama processes."""
    total = 0.0
    for proc in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if "ollama" in name and proc.info.get("memory_info"):
                total += proc.info["memory_info"].rss / (1024 * 1024)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return total


def get_system_memory_info() -> Dict:
    """Return total, used, available RAM (GB) and utilization percent."""
    vm = psutil.virtual_memory()
    return {
        "total_gb": round(vm.total / (1024**3), 2),
        "used_gb": round(vm.used / (1024**3), 2),
        "available_gb": round(vm.available / (1024**3), 2),
        "percent": round(vm.percent, 1),
    }


def compute_evaluation_summary(records: List[dict]) -> dict:
    """
    Compute standardized metrics from a list of 25 evaluation question records.

    Formulas (matching assignment rubric):
      Overall Accuracy (%) = (Sum of correctness scores / total_questions) * 100
      Answerable Accuracy (%) = (Sum of answerable scores / count_answerable) * 100
      Average Response Time (s) = Total response time / total_questions
      Hallucination Rate (%) = (Out-of-document questions hallucinated / count_ood) * 100
    """
    total = len(records)
    if total == 0:
        return {}

    answerable = [r for r in records if str(r.get("answer_in_document", "")).strip().lower() in ("yes", "true", "1")]
    ood = [r for r in records if r not in answerable]
    easy = [r for r in records if str(r.get("category", "")).strip().lower() == "easy"]
    hard = [r for r in records if str(r.get("category", "")).strip().lower() == "hard"]

    total_points = sum(float(r.get("correctness_score", 0.0)) for r in records)
    answerable_points = sum(float(r.get("correctness_score", 0.0)) for r in answerable)
    easy_points = sum(float(r.get("correctness_score", 0.0)) for r in easy)
    hard_points = sum(float(r.get("correctness_score", 0.0)) for r in hard)

    hallucination_count = sum(
        1 for r in ood if str(r.get("hallucination_status", "")).strip().lower() in ("hallucinated", "yes", "true")
    )
    times = [float(r.get("response_time_sec", 0.0)) for r in records]
    ram_vals = [float(r.get("total_ram_mb", r.get("process_ram_mb", 0.0))) for r in records]
    sys_ram_used = [float(r.get("system_ram_used_pct", 0.0)) for r in records]

    return {
        "total_questions": total,
        "answerable_count": len(answerable),
        "ood_count": len(ood),
        "total_earned_points": round(total_points, 2),
        "overall_accuracy_pct": round((total_points / total) * 100.0, 2),
        "answerable_accuracy_pct": round((answerable_points / len(answerable)) * 100.0, 2) if answerable else 0.0,
        "easy_accuracy_pct": round((easy_points / len(easy)) * 100.0, 2) if easy else 0.0,
        "hard_accuracy_pct": round((hard_points / len(hard)) * 100.0, 2) if hard else 0.0,
        "hallucination_count": hallucination_count,
        "hallucination_rate_pct": round((hallucination_count / len(ood)) * 100.0, 2) if ood else 0.0,
        "total_response_time_sec": round(sum(times), 2),
        "avg_response_time_sec": round(sum(times) / total, 2),
        "avg_ram_mb": round(sum(ram_vals) / total, 1) if ram_vals else 0.0,
        "peak_ram_mb": round(max(ram_vals), 1) if ram_vals else 0.0,
        "peak_system_ram_pct": round(max(sys_ram_used), 1) if sys_ram_used else 0.0,
    }
