import re
import sys
from pathlib import Path
import numpy as np

ABSCON_ROOT = Path("/Users/giseong/Desktop/models/LLM-AbsCon")
sys.path.insert(0, str(ABSCON_ROOT))
sys.path.insert(0, str(ABSCON_ROOT / "programs"))

from abscon.abstraction import ClevrAbstractor  # type: ignore  # noqa: E402
from abscon.concretization import ClevrConcretizer  # type: ignore  # noqa: E402
from evaluation_utils import evaluate_graph_with_scene  # type: ignore  # noqa: E402
from parser import ClevrParser  # type: ignore  # noqa: E402
from utils import partial_model_to_mermaid  # type: ignore  # noqa: E402


class HashingEncoder:
    """외부 다운로드 없이 동작하는 경량 인코더."""

    def __init__(self, dim: int = 128):
        self.dim = dim

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        vectors = []
        for text in texts:
            vec = [0.0] * self.dim
            for tok in re.findall(r"[a-z0-9_]+", str(text).lower()):
                vec[hash(tok) % self.dim] += 1.0
            norm = sum(v * v for v in vec) ** 0.5
            if norm > 0:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return np.array(vectors, dtype=float)


class AbsConBackendWrapper:
    """
    AbsCon의 추상화/구체화 파이프라인을 래핑.
    현재는 clevr를 중심으로 복원.
    """

    def __init__(self, dataset: str):
        self.dataset = dataset
        if dataset != "clevr":
            raise NotImplementedError("현재 복원판은 clevr만 지원합니다.")
        self.encoder = HashingEncoder()
        self.parser = ClevrParser()

    def run(self, candidates: list, description: str = "", dataset: str = None) -> str:
        _ = description
        _dataset = dataset or self.dataset
        if _dataset != "clevr":
            return ""
        try:
            valid = [c for c in candidates if c and c.strip() and len(c.strip()) > 10]
            if not valid:
                return ""

            # 요청한 실제 AbsCon API 형태를 우선 사용
            # (환경에 따라 encoder 인자가 필요할 수 있어 fallback 유지)
            try:
                abstractor = ClevrAbstractor()
            except Exception:
                abstractor = ClevrAbstractor(encoder=self.encoder)
            valid_graphs = 0
            for cand in valid:
                try:
                    graph = self.parser.parse(cand)
                    abstractor.add_concrete_model(graph)
                    valid_graphs += 1
                except Exception:
                    continue

            if valid_graphs == 0:
                return ""

            concretizer = ClevrConcretizer()
            concretized = concretizer.concretize(abstractor.get_partial_model())
            return partial_model_to_mermaid(concretized)
        except Exception:
            return ""

    def execute_clevr(self, mermaid_str: str, scene: dict = None) -> str:
        try:
            if scene is None:
                return ""
            return evaluate_graph_with_scene(mermaid_str, scene)
        except Exception:
            return ""
