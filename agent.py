"""
LiveKit STT Agent — faster-whisper (CPU, бесплатно)
Транскрибирует каждого участника отдельно и шлёт текст через DataChannel.

Язык фиксирован на "ru" по умолчанию (WHISPER_LANGUAGE env).
vad_filter=True — пропускает тихие чанки, не галлюцинирует на тишине.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections import defaultdict
from datetime import datetime
from typing import TYPE_CHECKING

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import AutoSubscribe, JobContext, WorkerOptions, cli

if TYPE_CHECKING:
    import numpy as np
    from faster_whisper import WhisperModel

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("stt-agent")

# ── Настройки ──────────────────────────────────────────────────────────────────
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")  # tiny | base | small

FORCE_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "ru")

CHUNK_SECONDS = float(os.getenv("CHUNK_SECONDS", "3"))
SAMPLE_RATE = 16000

# LiveKit Agents 0.8 launches jobs from this pool and needs at least one process.
NUM_IDLE_PROCESSES = max(1, int(os.getenv("NUM_IDLE_PROCESSES", "1")))

# load_threshold=0.65 (либкитовский дефолт) — доля CPU всей машины (psutil.cpu_percent,
# скользящее среднее ~2.5с), выше которой воркер помечает себя "at full capacity" и
# перестаёт брать новые комнаты. На слабом CPU каждый chunk инференса Whisper коротко
# продавливает этот порог → лог мигает full/available каждые несколько секунд.
# Подняли, чтобы воркер не флапал на кратковременных всплесках.
LOAD_THRESHOLD = float(os.getenv("LOAD_THRESHOLD", "0.85"))

session_transcript: dict[str, list] = defaultdict(list)
participant_is_mobile: dict[str, bool] = {}

TARGET_RMS = 0.10

# Минимальный RMS чтобы чанк вообще попал в Whisper.
# На десктопе VAD сам фильтрует тишину, но пропускает тихий фон/музыку —
# на таких чанках Whisper галлюцинирует ("СПОКОЙНАЯ МУЗЫКА", "СМЕХ" и т.п.),
# поэтому порог держим заметно выше нуля, а не полагаемся только на VAD.
# На мобилке — ещё выше, чтобы отсекать дальний фоновый шум без VAD.
SILENCE_THRESHOLD_DESKTOP = float(os.getenv("DESKTOP_SILENCE_THRESHOLD", "0.012"))
SILENCE_THRESHOLD_MOBILE  = float(os.getenv("MOBILE_SILENCE_THRESHOLD", "0.090"))


def load_model() -> WhisperModel:
    from faster_whisper import WhisperModel

    logger.info(f"Загружаем Whisper модель '{WHISPER_MODEL}' (CPU)...")
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    logger.info("Модель загружена ✓")
    return model


def transcribe_chunk(
    whisper: WhisperModel, audio_data: np.ndarray, is_mobile: bool = False
) -> tuple[str, str | None]:
    import numpy as np

    if len(audio_data) < SAMPLE_RATE * 0.3:
        return "", None

    rms = float(np.sqrt(np.mean(audio_data ** 2)))

    silence_threshold = SILENCE_THRESHOLD_MOBILE if is_mobile else SILENCE_THRESHOLD_DESKTOP
    if rms < silence_threshold:
        logger.info(f"chunk skipped (below threshold) rms={rms:.5f} threshold={silence_threshold:.5f} mobile={is_mobile}")
        return "", None

    if rms < TARGET_RMS:
        audio_data = np.clip(audio_data * (TARGET_RMS / rms), -1.0, 1.0)

    use_vad = not is_mobile
    logger.info(f"chunk rms={rms:.5f} mobile={is_mobile} vad={use_vad}")

    # beam_size=5 на мобилке (вместо 1 на десктопе, где есть VAD) — оправдано точностью
    # без VAD-фильтра, но в 5 раз дороже по CPU; это и раздувает пики нагрузки, которые
    # продавливают load_threshold. Держим компромисс — 2 вместо 5.
    transcribe_kwargs: dict = dict(
        language=FORCE_LANGUAGE,
        beam_size=2 if is_mobile else 1,
        vad_filter=use_vad,
        condition_on_previous_text=False,
    )
    if use_vad:
        transcribe_kwargs["vad_parameters"] = dict(min_silence_duration_ms=300)

    segments, info = whisper.transcribe(audio_data, **transcribe_kwargs)

    text = " ".join(s.text.strip() for s in segments).strip()
    if len(text) < 3:
        logger.info(f"chunk filtered (too short): '{text}'")
        return "", None

    logger.info(f"whisper → '{text}' lang={info.language}")
    return text, info.language


async def transcribe_participant_audio(
    audio_stream: rtc.AudioStream,
    participant: rtc.RemoteParticipant,
    room: rtc.Room,
    whisper: WhisperModel,
):
    import numpy as np

    identity = participant.identity
    role = participant.metadata or "participant"
    logger.info(f"Начинаем транскрипцию для {identity} (роль: {role})")

    buffer: list[np.ndarray] = []
    buffer_samples = 0
    target_samples = int(SAMPLE_RATE * CHUNK_SECONDS)
    frames_received = 0

    try:
        async for event in audio_stream:
            try:
                frame = event.frame

                raw = bytes(frame.data)
                if len(raw) % 2 != 0:
                    raw = raw[: len(raw) - 1]
                pcm_int16 = np.frombuffer(raw, dtype=np.int16)
                if frame.num_channels > 1:
                    pcm_int16 = pcm_int16[::frame.num_channels]
                pcm_float32 = pcm_int16.astype(np.float32) / 32768.0

                if frame.sample_rate and frame.sample_rate != SAMPLE_RATE:
                    ratio = SAMPLE_RATE / frame.sample_rate
                    new_len = int(len(pcm_float32) * ratio)
                    if new_len > 0:
                        pcm_float32 = np.interp(
                            np.linspace(0, len(pcm_float32) - 1, new_len),
                            np.arange(len(pcm_float32)),
                            pcm_float32,
                        ).astype(np.float32)

                if len(pcm_float32) == 0:
                    continue

                buffer.append(pcm_float32)
                buffer_samples += len(pcm_float32)
                frames_received += 1

                if buffer_samples >= target_samples:
                    chunk = np.concatenate(buffer)
                    buffer = []
                    buffer_samples = 0

                    # Read isMobile at chunk time so client_info updates take effect without restarting the stream
                    is_mobile = participant_is_mobile.get(identity, False)
                    logger.info(f"[{identity}] chunk ready: frames={frames_received} samples={len(chunk)} is_mobile={is_mobile}")
                    text, lang = await asyncio.get_event_loop().run_in_executor(
                        None, transcribe_chunk, whisper, chunk, is_mobile
                    )

                    if not text:
                        continue

                    logger.info(f"[{identity}] ({lang}): {text}")

                    entry = {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "participant": identity,
                        "role": role,
                        "text": text,
                        "lang": lang,
                    }
                    session_transcript[identity].append(entry)

                    try:
                        await room.local_participant.publish_data(
                            json.dumps({"type": "transcript_chunk", **entry}, ensure_ascii=False).encode(),
                        )
                        logger.info(f"[{identity}] published chunk ok")
                    except Exception as pub_err:
                        logger.error(f"[{identity}] publish_data failed: {pub_err}")

            except Exception as frame_err:
                logger.error(f"[{identity}] frame processing error: {frame_err}", exc_info=True)

    except asyncio.CancelledError:
        logger.info(f"[{identity}] transcription cancelled (frames_received={frames_received})")
        raise
    except Exception as fatal_err:
        logger.error(f"[{identity}] transcription task CRASHED (frames_received={frames_received}): {fatal_err}", exc_info=True)


def build_final_transcript() -> str:
    all_entries = [e for entries in session_transcript.values() for e in entries]
    all_entries.sort(key=lambda e: e["time"])

    lines = ["📝 КОНСПЕКТ", "=" * 40]
    for e in all_entries:
        role_label = {"tutor": "Репетитор", "student": "Ученик"}.get(e["role"], e["role"])
        lang_tag = f"[{e.get('lang', '?')}] " if e.get("lang") else ""
        lines.append(f"[{e['time']}] {e['participant']} ({role_label}): {lang_tag}{e['text']}")

    return "\n".join(lines)


def start_transcription(
    identity: str,
    track: rtc.Track,
    participant: rtc.RemoteParticipant,
    room: rtc.Room,
    active_streams: dict,
    whisper: WhisperModel,
):
    if identity in active_streams and not active_streams[identity].done():
        return
    logger.info(f"Начинаем транскрипцию для {identity}")
    task = asyncio.ensure_future(
        transcribe_participant_audio(rtc.AudioStream(track), participant, room, whisper)
    )

    def _on_done(t: asyncio.Task) -> None:
        if not t.cancelled() and t.exception():
            logger.error(f"[{identity}] transcription task ended with exception: {t.exception()}")

    task.add_done_callback(_on_done)
    active_streams[identity] = task


async def entrypoint(ctx: JobContext):
    logger.info(f"Агент подключается к комнате: {ctx.room.name}")
    whisper = await asyncio.to_thread(load_model)

    room = ctx.room
    active_streams: dict[str, asyncio.Task] = {}

    # Register handlers BEFORE connect so no events are missed
    @room.on("track_subscribed")
    def on_track_subscribed(
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ):
        if track.kind != rtc.TrackKind.KIND_AUDIO:
            return
        start_transcription(participant.identity, track, participant, room, active_streams, whisper)

    @room.on("track_unsubscribed")
    def on_track_unsubscribed(
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ):
        identity = participant.identity
        if identity in active_streams:
            active_streams[identity].cancel()
            del active_streams[identity]
            logger.info(f"Остановили транскрипцию для {identity}")

    @room.on("data_received")
    def on_data_received(*args):
        try:
            raw = args[0] if args else b""
            if hasattr(raw, "data"):
                raw = raw.data
            if not isinstance(raw, (bytes, bytearray)):
                return
            msg = json.loads(raw)
            if msg.get("type") == "client_info":
                identity = msg.get("identity", "")
                is_mobile = bool(msg.get("isMobile", False))
                participant_is_mobile[identity] = is_mobile
                logger.info(f"client_info: {identity} isMobile={is_mobile}")
                return
            if msg.get("type") == "transcript_request":
                final = build_final_transcript()
                all_entries = [e for entries in session_transcript.values() for e in entries]
                asyncio.ensure_future(
                    room.local_participant.publish_data(
                        json.dumps({
                            "type": "session_transcript",
                            "transcript": final,
                            "entries": all_entries,
                        }, ensure_ascii=False).encode(),
                    )
                )
        except Exception:
            pass

    @room.on("participant_disconnected")
    def on_participant_disconnected(participant: rtc.RemoteParticipant):
        entries = session_transcript.get(participant.identity, [])
        if entries:
            asyncio.ensure_future(
                room.local_participant.publish_data(
                    json.dumps({
                        "type": "participant_summary",
                        "participant": participant.identity,
                        "entries": entries,
                    }, ensure_ascii=False).encode(),
                )
            )

    @room.on("disconnected")
    def on_room_disconnected():
        final = build_final_transcript()
        logger.info("Итоговый конспект:\n" + final)
        asyncio.ensure_future(
            room.local_participant.publish_data(
                json.dumps({
                    "type": "session_transcript",
                    "transcript": final,
                    "entries": [e for entries in session_transcript.values() for e in entries],
                }, ensure_ascii=False).encode(),
            )
        )

    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)
    logger.info(f"Агент подключён. Участников в комнате: {len(room.remote_participants)}")

    # Pick up audio tracks already published before the agent joined.
    # publication.track is None if not yet subscribed — call set_subscribed(True)
    # to force subscription; track_subscribed will fire when it arrives.
    for participant in room.remote_participants.values():
        for publication in participant.track_publications.values():
            if publication.kind != rtc.TrackKind.KIND_AUDIO:
                continue
            track = publication.track
            if track:
                logger.info(f"Уже подписан на трек от {participant.identity}")
                start_transcription(participant.identity, track, participant, room, active_streams, whisper)
            else:
                logger.info(f"Форсируем подписку на трек от {participant.identity}")
                try:
                    publication.set_subscribed(True)
                except Exception as e:
                    logger.warning(f"set_subscribed failed for {participant.identity}: {e}")

    await asyncio.sleep(float("inf"))


if __name__ == "__main__":
    cli.run_app(WorkerOptions(
        entrypoint_fnc=entrypoint,
        num_idle_processes=NUM_IDLE_PROCESSES,
        load_threshold=LOAD_THRESHOLD,
    ))
