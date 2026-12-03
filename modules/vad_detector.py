# modules/vad_detector.py
import numpy as np
import torch


class SileroVADDetector:
    """Silero VADを用いた発話区間検出器。"""

    def __init__(self, threshold: float = 0.5, device: str | None = None) -> None:
        self.threshold = threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            trust_repo=True,
        )
        self.model.to(self.device).eval()

    def reset_states(self) -> None:
        self.model.reset_states()

    @torch.inference_mode()
    def is_speech(self, audio_chunk: np.ndarray, sample_rate: int = 16000) -> tuple[bool, float]:
        """音声チャンク（16kHz想定）に発話が含まれるかを判定する。"""
        if audio_chunk.size == 0:
            return False, 0.0

        # Silero VAD は 16kHz 時に 512 サンプル単位を推奨するため、必要なら分割して最大確率を取る
        win_size = 512 if sample_rate == 16000 else int(sample_rate * 0.032)
        wav = torch.from_numpy(audio_chunk.astype(np.float32)).to(self.device)

        if wav.numel() < win_size:
            prob = float(self.model(wav, sample_rate).item())
            return prob >= self.threshold, prob

        probs: list[float] = []
        for start in range(0, wav.numel() - win_size + 1, win_size):
            p = float(self.model(wav[start : start + win_size], sample_rate).item())
            probs.append(p)

        max_prob = max(probs) if probs else 0.0
        return max_prob >= self.threshold, max_prob