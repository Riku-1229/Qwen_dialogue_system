import queue
import re
import threading
import time
import numpy as np
import sounddevice as sd

from modules.asr_whisper import WhisperASR
from modules.llm_client import QwenLocalClient
from modules.similarity import SentenceSimilarityChecker
from modules.tts_voicebox import VoiceboxTTS
from modules.vad_detector import SileroVADDetector
from modules.vap_detector import VAPTurnDetector


def extract_speech_text(raw_text: str) -> str:
    """<think>...</think> ブロックを除去し、発話用の応答文だけを抽出する。"""
    text = raw_text.strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    else:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.strip()


def clear_queue(q: queue.Queue) -> int:
    """キュー内の要素をすべて破棄し、破棄した件数を返す。"""
    dropped = 0
    while True:
        try:
            q.get_nowait()
            dropped += 1
        except queue.Empty:
            break
    return dropped


def play_stream(
    tts: VoiceboxTTS,
    text: str,
    playing_event: threading.Event,
    play_label: str = "TTS",
) -> None:
    """VOICEVOXのストリーミング音声を再生する（再生中はマイク入力を停止）。"""
    playing_event.set()
    stream: sd.OutputStream | None = None
    print(f"[{play_label} Play Start] 再生開始: {text}")
    try:
        for pcm_chunk, sample_rate in tts.stream_synthesize(text):
            if pcm_chunk.size == 0:
                continue
            if stream is None:
                stream = sd.OutputStream(
                    samplerate=sample_rate,
                    channels=1,
                    dtype="float32",
                )
                stream.start()
            stream.write(pcm_chunk.reshape(-1, 1))
    finally:
        if stream is not None:
            stream.stop()
            stream.close()
        playing_event.clear()
        print(f"[{play_label} Play End] 再生終了")


def _generate_reply(llm: QwenLocalClient, user_text: str, gpu_lock: threading.Lock) -> str:
    with gpu_lock:
        responses = llm.generate_response([user_text])
    raw_reply = (
        responses[0]
        if isinstance(responses, list) and responses
        else str(responses or "")
    )
    return extract_speech_text(raw_reply)


def listen_worker(
    vad: SileroVADDetector,
    vap: VAPTurnDetector,
    asr: WhisperASR,
    similarity_checker: SentenceSimilarityChecker,
    initial_queue: queue.Queue[str],
    decision_queue: queue.Queue[tuple[str, str, float]],
    stop_event: threading.Event,
    playing_event: threading.Event,
    gpu_lock: threading.Lock,
    regen_stats: dict,
    sample_rate: int = 16000,
    chunk_sec: float = 0.25,
    min_speech_sec: float = 0.6,
    silence_hangover_sec: float = 0.5,
    min_rms_threshold: float = 0.015,
    post_play_cooldown_sec: float = 0.4,
    pre_roll_chunks: int = 1,
) -> None:
    """
    - 再生中はマイク入力を停止
    - VADで発話開始・発話終了を捕捉
    - VAP<=0.5で初回生成を開始しつつ、発話終了まで聞き続ける
    - VAD発話終了時に類似度を判定し、その結果を decision_queue へ送って再生へつなぐ
    """
    blocksize = int(sample_rate * chunk_sec)
    min_speech_samples = int(sample_rate * min_speech_sec)
    required_silence_chunks = max(1, int(np.ceil(silence_hangover_sec / chunk_sec)))

    utterance_chunks: list[np.ndarray] = []
    recent_chunks: list[np.ndarray] = []
    speaking = False
    speech_samples = 0
    silent_chunks = 0
    gen_started_in_turn = False
    gen_source_text = ""
    was_playing = False
    cooldown_until = 0.0

    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        blocksize=blocksize,
    ) as mic_stream:
        while not stop_event.is_set():
            if playing_event.is_set():
                was_playing = True
                utterance_chunks.clear()
                recent_chunks.clear()
                speaking = False
                speech_samples = 0
                silent_chunks = 0
                gen_started_in_turn = False
                gen_source_text = ""
                vad.reset_states()
                time.sleep(0.05)
                continue

            if was_playing:
                was_playing = False
                cooldown_until = time.monotonic() + post_play_cooldown_sec
                vad.reset_states()
                while True:
                    try:
                        avail = mic_stream.read_available
                    except Exception:
                        break
                    if avail < blocksize:
                        break
                    mic_stream.read(blocksize)

            if time.monotonic() < cooldown_until:
                time.sleep(0.02)
                continue

            chunk, _ = mic_stream.read(blocksize)
            mono_chunk = chunk[:, 0].copy()
            is_speech, vad_prob = vad.is_speech(mono_chunk, sample_rate=sample_rate)

            if not speaking:
                if pre_roll_chunks > 0:
                    recent_chunks.append(mono_chunk)
                    if len(recent_chunks) > pre_roll_chunks:
                        recent_chunks.pop(0)

                if is_speech:
                    speaking = True
                    silent_chunks = 0
                    gen_started_in_turn = False
                    gen_source_text = ""
                    utterance_chunks = list(recent_chunks) if recent_chunks else [mono_chunk]
                    recent_chunks.clear()
                    speech_samples = sum(c.size for c in utterance_chunks)
                    print(f"[VAD Start] 発話開始 (prob={vad_prob:.2f})")
                continue

            utterance_chunks.append(mono_chunk)
            speech_samples += mono_chunk.size

            if is_speech:
                silent_chunks = 0
            else:
                silent_chunks += 1

            # 1. VAP（prob <= 0.5）で初回生成を開始（聞き取りは継続、再生は判定後）
            if not gen_started_in_turn and speech_samples >= min_speech_samples:
                vap_res = vap.predict(mono_chunk, sample_rate=sample_rate)
                if vap_res.should_respond:
                    partial_audio = np.concatenate(utterance_chunks, axis=0)
                    rms = float(np.sqrt(np.mean(np.square(partial_audio))))
                    if rms >= min_rms_threshold:
                        with gpu_lock:
                            source_text = asr.transcribe(partial_audio).strip()
                        if source_text:
                            gen_started_in_turn = True
                            gen_source_text = source_text
                            print(
                                f"[VAP Trigger] prob={vap_res.user_speaking_prob:.2f} "
                                f"-> 初回生成開始: '{gen_source_text}'（聞き取り継続中）"
                            )
                            initial_queue.put(gen_source_text)

            # 2. VADで発話終了を捕捉し、類似度判定を実行
            if speech_samples >= min_speech_samples and silent_chunks >= required_silence_chunks:
                print(f"[VAD End] 発話終了を検知 (prob={vad_prob:.2f})")
                full_audio = np.concatenate(utterance_chunks, axis=0)
                utterance_chunks.clear()
                speaking = False
                speech_samples = 0
                silent_chunks = 0
                vad.reset_states()

                rms = float(np.sqrt(np.mean(np.square(full_audio))))
                if rms < min_rms_threshold:
                    gen_started_in_turn = False
                    gen_source_text = ""
                    continue

                with gpu_lock:
                    final_text = asr.transcribe(full_audio).strip()

                if final_text:
                    print(f"[User Final] {final_text}")
                    if gen_started_in_turn and gen_source_text:
                        should_regen, sim = similarity_checker.needs_regeneration(
                            gen_source_text, final_text
                        )
                        print(
                            f"[Similarity] 生成開始文='{gen_source_text}' vs 終了時文='{final_text}' "
                            f"-> sim={sim:.4f} (threshold={similarity_checker.threshold:.2f})"
                        )
                        if should_regen:
                            with regen_stats["lock"]:
                                regen_stats["count"] += 1
                            print(
                                f"[Decision: REGEN] 類似度 {sim:.4f} <= {similarity_checker.threshold:.2f} "
                                f"-> 以前生成分を削除し、完全文で再生成後に再生"
                            )
                            decision_queue.put(("regen", final_text, sim))
                        else:
                            print(
                                f"[Decision: USE_INIT] 類似度 {sim:.4f} > {similarity_checker.threshold:.2f} "
                                f"-> 再生成せずに初回生成分を再生"
                            )
                            decision_queue.put(("use_init", final_text, sim))
                    else:
                        print(f"[Decision: INIT_ONLY] VAP未発火のため完全文で生成後に再生: '{final_text}'")
                        decision_queue.put(("init_only", final_text, 0.0))

                gen_started_in_turn = False
                gen_source_text = ""


def run_dialogue(
    vad: SileroVADDetector,
    vap: VAPTurnDetector,
    asr: WhisperASR,
    llm: QwenLocalClient,
    tts: VoiceboxTTS,
    similarity_checker: SentenceSimilarityChecker,
) -> None:
    """
    初回生成を裏で進めつつ、発話終了時の類似度判定が終わってから再生する。
    """
    initial_queue: queue.Queue[str] = queue.Queue()
    decision_queue: queue.Queue[tuple[str, str, float]] = queue.Queue()
    stop_event = threading.Event()
    playing_event = threading.Event()
    gpu_lock = threading.Lock()
    regen_stats = {
        "lock": threading.Lock(),
        "count": 0,
    }

    pending_init_reply: str | None = None
    init_gen_done_event = threading.Event()

    def init_worker() -> None:
        nonlocal pending_init_reply
        while not stop_event.is_set():
            try:
                init_text = initial_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if not init_text:
                continue

            init_gen_done_event.clear()
            print(f"[INIT] 初回LLM生成を開始: '{init_text}'")
            reply = _generate_reply(llm, init_text, gpu_lock)
            pending_init_reply = reply if reply else None
            init_gen_done_event.set()
            print("[INIT] 初回LLM生成完了（類似度判定待ち）")

    init_thread = threading.Thread(target=init_worker, daemon=True)
    listener_thread = threading.Thread(
        target=listen_worker,
        args=(
            vad,
            vap,
            asr,
            similarity_checker,
            initial_queue,
            decision_queue,
            stop_event,
            playing_event,
            gpu_lock,
            regen_stats,
        ),
        daemon=True,
    )

    init_thread.start()
    listener_thread.start()

    print("対話を開始します。話しかけてください（終了するには Ctrl+C）。")

    try:
        while True:
            try:
                action, final_text, sim = decision_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            # 判定結果が出るまで初回生成の完了を待つ（進行中の場合）
            if action in ("regen", "use_init") and not init_gen_done_event.is_set():
                print("[Wait Init Gen] 初回生成の完了待ち...")
                while not stop_event.is_set() and not init_gen_done_event.wait(timeout=0.1):
                    pass

            if stop_event.is_set():
                break

            if action == "regen":
                if pending_init_reply is not None:
                    print(f"[REGEN Discard] 以前生成した初回応答を削除: '{pending_init_reply}'")
                    pending_init_reply = None
                clear_queue(initial_queue)

                with regen_stats["lock"]:
                    num = regen_stats["count"]
                print(f"[REGEN #{num}] 完全文で再生成を開始: '{final_text}'")
                regen_reply = _generate_reply(llm, final_text, gpu_lock)
                if regen_reply:
                    print(f"[Assistant][再生成 #{num} / sim={sim:.4f}] {regen_reply}")
                    play_stream(tts, regen_reply, playing_event, play_label=f"REGEN#{num}")

            elif action == "use_init":
                reply_to_play = pending_init_reply
                pending_init_reply = None
                if reply_to_play:
                    print(f"[Assistant][初回生成採用 / sim={sim:.4f}] {reply_to_play}")
                    play_stream(tts, reply_to_play, playing_event, play_label="INIT")
                elif final_text:
                    fallback_reply = _generate_reply(llm, final_text, gpu_lock)
                    if fallback_reply:
                        print(f"[Assistant][代替生成] {fallback_reply}")
                        play_stream(tts, fallback_reply, playing_event, play_label="FALLBACK")

            elif action == "init_only":
                reply = _generate_reply(llm, final_text, gpu_lock)
                if reply:
                    print(f"[Assistant][VAP未発火生成] {reply}")
                    play_stream(tts, reply, playing_event, play_label="INIT_ONLY")

            time.sleep(0.05)
    finally:
        stop_event.set()
        init_thread.join(timeout=2.0)
        listener_thread.join(timeout=2.0)
        print(f"[終了サマリ] 再生成が発生した回数: {regen_stats['count']} 回")


if __name__ == "__main__":
    print("[起動] モジュールを初期化しています...")
    vad_detector = SileroVADDetector()
    vap_detector = VAPTurnDetector()
    similarity_checker = SentenceSimilarityChecker()
    whisper_asr = WhisperASR()
    llm = QwenLocalClient()
    voicebox_tts = VoiceboxTTS()

    try:
        run_dialogue(
            vad=vad_detector,
            vap=vap_detector,
            asr=whisper_asr,
            llm=llm,
            tts=voicebox_tts,
            similarity_checker=similarity_checker,
        )
    except KeyboardInterrupt:
        print("\n対話を終了しました。")