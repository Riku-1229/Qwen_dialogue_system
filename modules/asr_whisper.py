import numpy as np
import torch
from faster_whisper import WhisperModel


class WhisperASR:
    """CTranslate2（faster-whisper）を用いたGPU向けWhisper音声認識モジュール。"""

    def __init__(
        self,
        model_size: str = "large-v3-turbo",
        language: str = "ja",
        device: str = "cuda",
        compute_type: str = "float16",
    ) -> None:
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Whisper推論にGPU（cuda）が指定されましたが、CUDAが利用できません。")

        self.model_size = model_size
        self.language = language
        self.device = device
        self.compute_type = compute_type
        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
        )

    def transcribe(self, audio: np.ndarray) -> str:
        """16kHzモノラルfloat32音声配列からテキストへ変換する。"""
        if audio.size == 0:
            return ""

        audio_f32 = audio.astype(np.float32)
        if np.max(np.abs(audio_f32)) > 1.0:
            audio_f32 = audio_f32 / 32768.0

        segments, _ = self.model.transcribe(
            audio_f32,
            language=self.language,
            beam_size=1,
            vad_filter=False,
        )
        return "".join(seg.text for seg in segments).strip()