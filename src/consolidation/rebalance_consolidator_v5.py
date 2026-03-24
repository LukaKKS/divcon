import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.clustering.structural_cluster import (  # noqa: E402
    cluster_candidates,
    get_cluster_representative,
    get_most_different,
    measure_diversity,
)


def rebalance_candidates_v5(
    candidates: list,
    threshold: float = 0.8,
    target_n: int = 10,
    large_cluster_size: int = 5,
) -> dict:
    """
    DivCon v5.1 후보 재구성.
    """
    valid = [c for c in candidates if c and c.strip() and c.strip() != "graph LR"]

    if not valid:
        return {
            "rebalanced": candidates,
            "n_clusters": 0,
            "cluster_sizes": [],
            "intervened": False,
            "diversity_before": {},
            "diversity_after": {},
        }

    diversity_before = measure_diversity(valid)
    clusters = cluster_candidates(valid, threshold)
    n_clusters = len(clusters)

    if n_clusters == 1:
        return {
            "rebalanced": candidates[:target_n],
            "n_clusters": 1,
            "cluster_sizes": [len(clusters[0])],
            "intervened": False,
            "diversity_before": diversity_before,
            "diversity_after": diversity_before,
        }

    selected = []
    for cluster in clusters:
        rep1_idx = get_cluster_representative(valid, cluster)
        if len(cluster) >= large_cluster_size:
            rep2_idx = get_most_different(valid, cluster, rep1_idx)
            selected.append(valid[rep1_idx])
            if rep2_idx != rep1_idx:
                selected.append(valid[rep2_idx])
        else:
            selected.append(valid[rep1_idx])

    if len(selected) < target_n:
        small_clusters = sorted(clusters, key=len)
        i = 0
        while len(selected) < target_n and len(small_clusters) > 0:
            cluster = small_clusters[i % len(small_clusters)]
            rep_idx = get_cluster_representative(valid, cluster)
            selected.append(valid[rep_idx])
            i += 1

    rebalanced = selected[:target_n]
    diversity_after = measure_diversity(rebalanced)

    return {
        "rebalanced": rebalanced,
        "n_clusters": n_clusters,
        "cluster_sizes": [len(c) for c in clusters],
        "intervened": True,
        "diversity_before": diversity_before,
        "diversity_after": diversity_after,
    }
