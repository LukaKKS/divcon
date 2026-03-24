import re
import sys
from pathlib import Path

ABSCON_ROOT = Path("/Users/giseong/Desktop/models/LLM-AbsCon")
sys.path.insert(0, str(ABSCON_ROOT))
sys.path.insert(0, str(ABSCON_ROOT / "programs"))


def extract_tokens(graph_str: str) -> set:
    """Mermaid 그래프에서 노드 레이블 추출."""
    labels = re.findall(r'\["([^"]+)"\]', graph_str or "")
    return {l for l in labels if l and not l.isdigit()}


def f1_score(pred: str, gt: str) -> dict:
    """토큰 기반 F1 계산 (PAGED/WordNet용)."""
    pred_t = extract_tokens(pred)
    gt_t = extract_tokens(gt)

    if not gt_t:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    tp = len(pred_t & gt_t)
    precision = tp / len(pred_t) if pred_t else 0.0
    recall = tp / len(gt_t)
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_output(pred: str, gt: str, dataset: str, scene: dict = None) -> dict:
    """
    데이터셋별 평가.
    Clevr: 실행 기반 정확도 (scene 필요)
    PAGED/WordNet: 토큰 F1
    """
    if dataset == "clevr":
        try:
            from evaluation_utils import evaluate_graph_with_scene

            if scene is None:
                return {"f1": 0.0, "pred_answer": None}
            pred_answer = evaluate_graph_with_scene(pred, scene)
            correct = str(pred_answer) == str(gt)
            return {"f1": 1.0 if correct else 0.0, "pred_answer": pred_answer}
        except Exception:
            return {"f1": 0.0, "pred_answer": None}
    return f1_score(pred, gt)
