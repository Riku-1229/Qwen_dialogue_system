import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


class SentenceSimilarityChecker:
    """sonoisa/sentence-bert-base-ja-mean-tokens-v2 を用いた文類似度判定器。"""

    def __init__(
        self,
        model_name: str = "sonoisa/sentence-bert-base-ja-mean-tokens-v2",
        threshold: float = 0.9,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.threshold = threshold
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def encode(self, text: str) -> np.ndarray:
        """文を平均プーリング（mean pooling）して埋め込みベクトルを返す。"""
        encoded = self.tokenizer(
            [text],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(self.device)

        model_output = self.model(**encoded)
        token_embeddings = model_output.last_hidden_state
        attention_mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()

        sum_embeddings = torch.sum(token_embeddings * attention_mask, dim=1)
        sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
        mean_pooled = sum_embeddings / sum_mask
        return mean_pooled[0].cpu().numpy()

    def similarity(self, text_a: str, text_b: str) -> float:
        """2文のコサイン類似度（-1.0〜1.0）を返す。"""
        a = text_a.strip()
        b = text_b.strip()
        if not a or not b:
            return 0.0
        if a == b:
            return 1.0

        vec_a = self.encode(a)
        vec_b = self.encode(b)
        norm_a = float(np.linalg.norm(vec_a))
        norm_b = float(np.linalg.norm(vec_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

    def needs_regeneration(self, initial_text: str, final_text: str) -> tuple[bool, float]:
        """類似度が threshold（デフォルト 0.9）以下なら True（再生成する）を返す。"""
        sim = self.similarity(initial_text, final_text)
        return sim <= self.threshold, sim