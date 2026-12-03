from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class VAPResult:
    user_speaking_prob: float
    should_respond: bool


class VAPTurnDetector:
    """VAP（Voice Activity Projection）を用いた発話終了検出器。"""

    def __init__(
        self,
        threshold: float = 0.3,
        device: str | None = None,
    ) -> None:
        self.threshold = threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # 必要に応じてVAPモデル（例: VAP / TurnGPT系モデルや音声エンコーダ）をロード
        # self.model = load_vap_model().to(self.device).eval()

    @torch.inference_mode()
    def predict(self, audio_chunk: np.ndarray, sample_rate: int = 16000) -> VAPResult:
        """音声チャンクからユーザー発話確率を推定し、応答開始可否を返す。"""
        if audio_chunk.size == 0:
            prob = 0.0
        else:
            # 実運用ではVAPモデルへ音声特徴量/波形を入力して次フレームのユーザー発話確率を取得
            # ここではRMSエネルギーを仮の確率指標としてフォールバック計算する例を示す
            rms = float(np.sqrt(np.mean(np.square(audio_chunk.astype(np.float32)))))
            prob = float(np.clip(rms * 10.0, 0.0, 1.0))

        return VAPResult(
            user_speaking_prob=prob,
            should_respond=prob <= self.threshold,
        )