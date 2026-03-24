import re
from itertools import combinations


def extract_node_labels(graph_str: str) -> set:
    """
    Mermaid 그래프 문자열에서 노드 레이블 추출.
    숫자 ID 제외, 실제 연산 이름만 추출.
    """
    labels = re.findall(r'\["([^"]+)"\]', graph_str or "")
    if not labels:
        labels = re.findall(r"\[([^\[\]]+)\]", graph_str or "")
    return {l.strip() for l in labels if l.strip() and not l.strip().isdigit()}


def jaccard_similarity(set_a: set, set_b: set) -> float:
    """두 집합의 Jaccard 유사도."""
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def avg_jaccard(candidates: list) -> float:
    """후보들 간 평균 Jaccard 유사도."""
    sets = [extract_node_labels(c) for c in candidates if c]
    if len(sets) < 2:
        return 0.0
    scores = []
    for a, b in combinations(sets, 2):
        scores.append(jaccard_similarity(a, b))
    return sum(scores) / len(scores) if scores else 0.0


def cluster_candidates(candidates: list, threshold: float = 0.8) -> list:
    """
    Greedy 클러스터링.
    threshold 이상 유사하면 같은 클러스터.

    Returns:
        클러스터 리스트. 각 클러스터는 후보 인덱스 리스트.
        예: [[0,1,2,3], [4,5], [6,7,8,9]]
    """
    if not candidates:
        return []

    valid_indices = [i for i, c in enumerate(candidates) if c and c.strip()]
    if not valid_indices:
        return []

    label_sets = {i: extract_node_labels(candidates[i]) for i in valid_indices}
    clusters = [[valid_indices[0]]]

    for i in valid_indices[1:]:
        best_cluster = None
        best_sim = 0.0

        for j, cluster in enumerate(clusters):
            rep = label_sets[cluster[0]]
            sim = jaccard_similarity(label_sets[i], rep)
            if sim > best_sim:
                best_sim = sim
                best_cluster = j

        if best_sim >= threshold:
            clusters[best_cluster].append(i)
        else:
            clusters.append([i])

    return clusters


def get_cluster_representative(candidates: list, cluster: list) -> int:
    """
    클러스터에서 대표 후보 인덱스 반환.
    클러스터 내 평균 유사도 가장 높은 후보 (centroid).
    """
    if len(cluster) == 1:
        return cluster[0]

    label_sets = [extract_node_labels(candidates[i]) for i in cluster]
    best_idx = cluster[0]
    best_avg = -1.0

    for i, idx in enumerate(cluster):
        sims = [
            jaccard_similarity(label_sets[i], label_sets[j])
            for j in range(len(cluster))
            if j != i
        ]
        avg = sum(sims) / len(sims) if sims else 0.0
        if avg > best_avg:
            best_avg = avg
            best_idx = idx

    return best_idx


def get_most_different(candidates: list, cluster: list, rep_idx: int) -> int:
    """
    클러스터에서 대표(rep_idx)와 가장 다른 후보 인덱스 반환.
    v5.1에서 큰 클러스터 두 번째 대표 선출에 사용.
    """
    if len(cluster) <= 1:
        return rep_idx

    rep_set = extract_node_labels(candidates[rep_idx])
    min_sim = 1.0
    most_diff_idx = rep_idx

    for idx in cluster:
        if idx == rep_idx:
            continue
        sim = jaccard_similarity(rep_set, extract_node_labels(candidates[idx]))
        if sim < min_sim:
            min_sim = sim
            most_diff_idx = idx

    return most_diff_idx


def measure_diversity(candidates: list) -> dict:
    """
    후보 집합의 다양성 지표.
    """
    valid = [c for c in candidates if c and c.strip()]
    if len(valid) < 2:
        return {"avg_jaccard": 0.0, "n_clusters": 1, "collapse_detected": False}

    jac = avg_jaccard(valid)
    clusters = cluster_candidates(valid, threshold=0.8)
    n_clusters = len(clusters)

    return {
        "avg_jaccard": jac,
        "n_clusters": n_clusters,
        "collapse_detected": jac > 0.8 or n_clusters < 2,
    }
