import argparse
import json
import re
import sys
from itertools import combinations
from pathlib import Path

from tqdm import tqdm

DIVCON_ROOT = Path("/Users/giseong/Desktop/models/divcon")
ABSCON_ROOT = Path("/Users/giseong/Desktop/models/LLM-AbsCon")
FAILURES_PATH = Path("/Users/giseong/Desktop/models/abscon_analysis/failures.json")

sys.path.insert(0, str(DIVCON_ROOT))

from src.consolidation.cluster_consolidator import AbsConBackendWrapper
from src.consolidation.rebalance_consolidator_v5 import rebalance_candidates_v5
from src.evaluation.metrics import evaluate_output


def extract_labels(graph_str: str) -> set:
    labels = re.findall(r'\["([^"]+)"\]', graph_str or "")
    return {l for l in labels if l and not l.isdigit()}


def avg_jaccard(candidates: list) -> float:
    sets = [extract_labels(c) for c in candidates if c]
    if len(sets) < 2:
        return 0.0
    scores = []
    for a, b in combinations(sets, 2):
        union = a | b
        if union:
            scores.append(len(a & b) / len(union))
    return sum(scores) / len(scores) if scores else 0.0


def load_clevr_scenes_answers() -> tuple[dict, dict]:
    with open(ABSCON_ROOT / "programs" / "data" / "clevr.json", encoding="utf-8") as f:
        questions = json.load(f)["questions"]
    with open(ABSCON_ROOT / "programs" / "data" / "scenes.json", encoding="utf-8") as f:
        scenes = json.load(f)["scenes"]

    gt_answer_by_id = {}
    scene_by_id = {}
    for idx, q in enumerate(questions):
        scene = scenes[q["image_index"]]
        ans = str(q["answer"])
        qid = q.get("question_index", idx)
        gt_answer_by_id[idx] = ans
        scene_by_id[idx] = scene
        gt_answer_by_id[qid] = ans
        scene_by_id[qid] = scene
    return scene_by_id, gt_answer_by_id


def load_collapse_cases(jaccard_threshold: float = 0.8) -> list:
    with open(FAILURES_PATH, encoding="utf-8") as f:
        failures = json.load(f)

    all_clevr = [c for c in failures if c.get("dataset") == "clevr"]
    collapse_cases = []
    for case in all_clevr:
        candidates = case.get("candidates", [])
        if not candidates:
            continue
        jac = avg_jaccard(candidates)
        case["computed_jaccard"] = jac
        if jac >= jaccard_threshold:
            collapse_cases.append(case)

    print(f"전체 clevr 케이스: {len(all_clevr)}개")
    print(
        f"Collapse 케이스 (Jaccard >= {jaccard_threshold}): "
        f"{len(collapse_cases)}개 ({(len(collapse_cases) / len(all_clevr)):.1%})"
    )
    return collapse_cases


def run_experiment(jaccard_threshold: float, divcon_threshold: float, output_dir: str) -> None:
    print(f"\n[1/4] Collapse 케이스 추출 중 (Jaccard >= {jaccard_threshold})...")
    collapse_cases = load_collapse_cases(jaccard_threshold)
    if not collapse_cases:
        print("Collapse 케이스 없음.")
        return

    print("[2/4] Clevr scene/answer 로드...")
    scene_by_id, answer_by_id = load_clevr_scenes_answers()

    print("[3/4] DivCon(v5.1-style) + AbsCon backend 실행 중...")
    backend = AbsConBackendWrapper("clevr")
    results = []
    for case in tqdm(collapse_cases):
        qid = int(case["id"])
        scene = scene_by_id.get(qid)
        gt_answer = answer_by_id.get(qid, str(case.get("ground_truth", "")))
        if scene is None:
            continue

        rebalance = rebalance_candidates_v5(
            case.get("candidates", []), threshold=divcon_threshold, target_n=10
        )
        divcon_output = backend.run(rebalance["rebalanced"], case.get("description", ""), "clevr")
        divcon_f1 = evaluate_output(divcon_output, gt_answer, "clevr", scene)["f1"]
        abscon_f1 = float(case.get("f1_score", 0.0))

        results.append(
            {
                "id": qid,
                "abscon_f1": abscon_f1,
                "divcon_f1": divcon_f1,
                "diff": divcon_f1 - abscon_f1,
                "computed_jaccard": case["computed_jaccard"],
                "n_clusters": rebalance["n_clusters"],
                "cluster_sizes": rebalance["cluster_sizes"],
                "ground_truth": gt_answer,
                "abscon_output": case.get("abscon_output", ""),
                "divcon_output": divcon_output,
            }
        )

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / "collapse_experiment_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("[4/4] 결과 집계...")
    if not results:
        print("결과가 없습니다.")
        return

    abscon_avg = sum(r["abscon_f1"] for r in results) / len(results)
    divcon_avg = sum(r["divcon_f1"] for r in results) / len(results)
    diff = divcon_avg - abscon_avg
    better = sum(1 for r in results if r["divcon_f1"] > r["abscon_f1"])
    equal = sum(1 for r in results if r["divcon_f1"] == r["abscon_f1"])
    worse = sum(1 for r in results if r["divcon_f1"] < r["abscon_f1"])

    print("\n" + "=" * 50)
    print(f"Collapse 실험 결과 (Jaccard >= {jaccard_threshold})")
    print(f"케이스 수: {len(results)}개")
    print("=" * 50)
    print(f"\nAbsCon avg F1: {abscon_avg:.4f}")
    print(f"DivCon  avg F1: {divcon_avg:.4f}")
    print(f"차이: {'+' if diff >= 0 else ''}{diff:.4f}")
    print(f"\nDivCon > AbsCon: {better}개 ({better / len(results):.1%})")
    print(f"DivCon = AbsCon: {equal}개 ({equal / len(results):.1%})")
    print(f"DivCon < AbsCon: {worse}개 ({worse / len(results):.1%})")
    print(f"\n결과 저장: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jaccard_threshold", type=float, default=0.8)
    parser.add_argument("--divcon_threshold", type=float, default=0.8)
    parser.add_argument("--output_dir", default="./results/collapse_experiment")
    args = parser.parse_args()

    run_experiment(
        jaccard_threshold=args.jaccard_threshold,
        divcon_threshold=args.divcon_threshold,
        output_dir=args.output_dir,
    )
