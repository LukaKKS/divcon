import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

DIVCON_ROOT = Path("/Users/giseong/Desktop/models/divcon")
ABSCON_ROOT = Path("/Users/giseong/Desktop/models/LLM-AbsCon")
sys.path.insert(0, str(ABSCON_ROOT))
sys.path.insert(0, str(ABSCON_ROOT / "programs"))
sys.path.insert(0, str(DIVCON_ROOT))

from src.consolidation.cluster_consolidator import AbsConBackendWrapper
from src.consolidation.rebalance_consolidator_v5 import rebalance_candidates_v5
from src.evaluation.metrics import evaluate_output


def load_candidates(dataset: str, n_samples: int) -> list:
    base = ABSCON_ROOT / "programs/results/temperature/0.7/gpt-4o-mini" / dataset
    candidate_dfs = []
    for i in range(1, 11):
        p = base / f"results_{i}.csv"
        if p.exists():
            candidate_dfs.append(pd.read_csv(p, index_col=0))

    abscon_df = pd.read_csv(base / "results_abscon_10.csv", index_col=0)

    if dataset == "clevr":
        with open(ABSCON_ROOT / "programs/data/clevr.json", encoding="utf-8") as f:
            questions = json.load(f)["questions"]
        with open(ABSCON_ROOT / "programs/data/scenes.json", encoding="utf-8") as f:
            scenes = json.load(f)["scenes"]
        ground_truths = [str(q["answer"]) for q in questions]
        descriptions = [q["question"] for q in questions]
        scenes_list = [scenes[q["image_index"]] for q in questions]
    else:
        ground_truths = [""] * len(abscon_df)
        descriptions = [""] * len(abscon_df)
        scenes_list = [None] * len(abscon_df)

    samples = []
    for i in range(min(n_samples, len(abscon_df))):
        candidates = [str(df.iloc[i, 0]) for df in candidate_dfs if i < len(df)]
        samples.append(
            {
                "id": i,
                "description": descriptions[i],
                "ground_truth": ground_truths[i],
                "scene": scenes_list[i],
                "candidates": candidates,
                "abscon_output": str(abscon_df.iloc[i, 0]),
            }
        )
    return samples


def run(dataset, n_samples, output_dir, threshold):
    print(f"[1/3] {dataset} 데이터 로드...")
    samples = load_candidates(dataset, n_samples)

    print("[2/3] AbsCon backend 초기화...")
    backend = AbsConBackendWrapper(dataset)

    print("[3/3] DivCon v5.1 실행...")
    results = []
    for sample in tqdm(samples):
        rebalance = rebalance_candidates_v5(sample["candidates"], threshold=threshold)
        try:
            divcon_output = backend.run(rebalance["rebalanced"], sample["description"])
        except Exception:
            divcon_output = ""

        divcon_metrics = evaluate_output(
            divcon_output, sample["ground_truth"], dataset, sample.get("scene")
        )
        abscon_metrics = evaluate_output(
            sample["abscon_output"], sample["ground_truth"], dataset, sample.get("scene")
        )

        results.append(
            {
                "id": sample["id"],
                "divcon_output": divcon_output,
                "divcon_f1": divcon_metrics["f1"],
                "abscon_output": sample["abscon_output"],
                "abscon_f1": abscon_metrics["f1"],
                "n_clusters": rebalance["n_clusters"],
                "intervened": rebalance["intervened"],
                "cluster_sizes": rebalance["cluster_sizes"],
            }
        )

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out = f"{output_dir}/{dataset}_v5_results.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    divcon_f1 = sum(r["divcon_f1"] for r in results) / len(results)
    abscon_f1 = sum(r["abscon_f1"] for r in results) / len(results)
    diff = divcon_f1 - abscon_f1
    intervened = sum(1 for r in results if r["intervened"])

    print("\n" + "=" * 40)
    print(f"AbsCon F1:  {abscon_f1:.4f}")
    print(f"DivCon  F1: {divcon_f1:.4f}")
    print(f"차이: {'+' if diff >= 0 else ''}{diff:.4f}")
    print(f"개입한 케이스: {intervened}/{len(results)}")
    print(f"결과: {out}")
    print("=" * 40)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=["clevr", "paged", "wordnet"], required=True
    )
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--output_dir", default="./results/divcon_v5_new")
    parser.add_argument("--threshold", type=float, default=0.8)
    args = parser.parse_args()
    run(args.dataset, args.n_samples, args.output_dir, args.threshold)
