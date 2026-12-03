from collections.abc import Iterator
import io
import wave
import numpy as np
import requests


class VoiceboxTTS:
    """VOICEVOXエンジンの /audio_query および /streaming_synthesis を用いた音声合成モジュール。"""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:50021",
        speaker_id: int = 1,
        segment_length: float = 0.3,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.speaker_id = speaker_id
        self.segment_length = segment_length
        self.timeout = timeout

    def _create_audio_query(self, text: str) -> dict:
        res = requests.post(
            f"{self.base_url}/audio_query",
            params={"text": text, "speaker": self.speaker_id},
            timeout=self.timeout,
        )
        res.raise_for_status()
        return res.json()

    @staticmethod
    def _pcm_bytes_to_float32(raw_bytes: bytes, sampwidth: int) -> np.ndarray:
        if not raw_bytes:
            return np.zeros(0, dtype=np.float32)
        if sampwidth == 2:
            return np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if sampwidth == 4:
            return np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
        return np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0

    def stream_synthesize(
        self,
        text: str,
        segment_length: float | None = None,
        chunk_size: int = 4096,
    ) -> Iterator[tuple[np.ndarray, int]]:
        """音声全体を待たずに /streaming_synthesis から (pcm_float32, sample_rate) を順次yieldする。"""
        if not text.strip():
            return

        audio_query = self._create_audio_query(text)
        seg_len = self.segment_length if segment_length is None else segment_length

        with requests.post(
            f"{self.base_url}/streaming_synthesis",
            params={"speaker": self.speaker_id, "segment_length": seg_len},
            json=audio_query,
            stream=True,
            timeout=self.timeout,
        ) as res:
            res.raise_for_status()

            header_buf = bytearray()
            sample_rate: int | None = None
            sampwidth: int | None = None
            header_parsed = False

            for raw_chunk in res.iter_content(chunk_size=chunk_size):
                if not raw_chunk:
                    continue

                if not header_parsed:
                    header_buf.extend(raw_chunk)
                    # 標準WAVヘッダー（44バイト）が揃うまでバッファリング
                    if len(header_buf) < 44:
                        continue
                    with wave.open(io.BytesIO(bytes(header_buf[:44])), "rb") as wf:
                        sample_rate = wf.getframerate()
                        sampwidth = wf.getsampwidth()
                    header_parsed = True

                    remainder = bytes(header_buf[44:])
                    if remainder and sample_rate is not None and sampwidth is not None:
                        yield self._pcm_bytes_to_float32(remainder, sampwidth), sample_rate
                else:
                    if sample_rate is not None and sampwidth is not None:
                        yield self._pcm_bytes_to_float32(raw_chunk, sampwidth), sample_rate

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """既存インターフェース互換：全チャンクを結合して (pcm_float32, sample_rate) を返す。"""
        if not text.strip():
            return np.zeros(0, dtype=np.float32), 24000

        chunks: list[np.ndarray] = []
        sample_rate = 24000
        for pcm_chunk, sr in self.stream_synthesize(text):
            sample_rate = sr
            if pcm_chunk.size > 0:
                chunks.append(pcm_chunk)

        if not chunks:
            return np.zeros(0, dtype=np.float32), sample_rate
        return np.concatenate(chunks, axis=0), sample_rate