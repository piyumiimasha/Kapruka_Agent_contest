import asyncio
import json
import unicodedata
from datetime import timedelta
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from groq import AsyncGroq

from api.middleware.auth import read_session_id
from config.settings import settings
from utils.logger import get_logger

log = get_logger("VoiceRoute")
router = APIRouter()

CLIP_TOPIC = "kapruka.voice.clip"
RESULT_TOPIC = "kapruka.voice.result"
BROWSER_IDENTITY = "speaker"
TRANSCRIBER_IDENTITY = "transcriber"
ROOM_TTL = 60
MAX_CLIP_BYTES = 1024 * 1024
MAX_ROOMS = 16
AUDIO_FORMATS = {"audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "mp4"}
VoiceLanguage = Literal["si", "en", "auto"]

_sessions: dict[str, asyncio.Task] = {}


@router.get("/status")
async def voice_status():
    return {"enabled": settings.voice_enabled}


@router.post("/session")
async def create_voice_session(request: Request, language: VoiceLanguage = "si"):
    if not settings.voice_enabled:
        raise HTTPException(503, "Voice input is not configured.")
    session_id = read_session_id(request)
    if session_id is None:
        raise HTTPException(401, "Sign in again to use voice input.")
    if session_id in _sessions or len(_sessions) >= MAX_ROOMS:
        raise HTTPException(429, "Voice input is busy. Try again in a moment.")

    # The text app can run without the optional LiveKit SDKs installed.
    try:
        from livekit import api, rtc
    except ImportError as exc:
        log.error("Install the optional LiveKit dependencies to enable voice input")
        raise HTTPException(503, "Voice input is unavailable.") from exc

    room_name = f"kapruka-voice-{uuid4().hex}"
    grants = api.VideoGrants(room_join=True, room=room_name, can_publish=False,
                             can_subscribe=False, can_publish_data=True)
    tokens = api.AccessToken(settings.livekit_api_key, settings.livekit_api_secret)
    tokens.with_grants(grants).with_ttl(timedelta(seconds=ROOM_TTL))
    browser_token = tokens.with_identity(BROWSER_IDENTITY).to_jwt()
    server_token = tokens.with_identity(TRANSCRIBER_IDENTITY).to_jwt()

    ready = asyncio.get_running_loop().create_future()
    room = rtc.Room()
    task = asyncio.create_task(
        _serve_room(room, server_token, rtc.RoomOptions(auto_subscribe=False), ready, language)
    )
    _sessions[session_id] = task

    def release(finished):
        _sessions.pop(session_id, None)
        if not ready.done():
            ready.set_result(False)
        if not finished.cancelled() and finished.exception() is not None:
            log.warning(f"Could not close LiveKit room: {type(finished.exception()).__name__}")

    task.add_done_callback(release)

    try:
        if not await ready:
            raise HTTPException(502, "Could not connect to LiveKit. Try again.")
    except asyncio.CancelledError:
        task.cancel()
        raise

    return JSONResponse({"url": settings.livekit_url, "token": browser_token},
                        headers={"Cache-Control": "no-store"})


async def close_voice_sessions():
    tasks = list(_sessions.values())
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def _serve_room(room, token, options, ready, language: VoiceLanguage):
    clip = asyncio.get_running_loop().create_future()
    task = asyncio.current_task()
    closing = False

    def receive_clip(reader, participant_identity):
        if participant_identity == BROWSER_IDENTITY and not clip.done():
            clip.set_result(reader)

    @room.on("participant_disconnected")
    def on_participant_disconnected(participant):
        if participant.identity == BROWSER_IDENTITY and not closing:
            task.cancel()

    @room.on("disconnected")
    def on_disconnected(_reason):
        if not closing:
            task.cancel()

    room.register_byte_stream_handler(CLIP_TOPIC, receive_clip)
    try:
        async with asyncio.timeout(12):
            await room.connect(settings.livekit_url, token, options=options)
        ready.set_result(True)

        async with asyncio.timeout(ROOM_TTL):
            reader = await clip
            result = await _transcribe_clip(reader, language)
            await room.local_participant.send_text(
                json.dumps(result, ensure_ascii=False), topic=RESULT_TOPIC,
                destination_identities=[BROWSER_IDENTITY], compress=False,
            )
            # Stay connected until the browser receives the result and leaves.
            await asyncio.Future()
    except TimeoutError:
        if not ready.done():
            log.warning("LiveKit connection timed out")
    except Exception as exc:
        log.warning(f"Voice room failed: {type(exc).__name__}")
    finally:
        closing = True
        if not ready.done():
            ready.set_result(False)
        await room.disconnect()


async def _transcribe_clip(reader, language: VoiceLanguage):
    mime_type = reader.info.mime_type.split(";", 1)[0].strip().lower()
    extension = AUDIO_FORMATS.get(mime_type)
    if extension is None:
        return {"error": "This audio format is unsupported. Try another browser."}

    expected_size = reader.info.size
    if expected_size is None or not 0 < expected_size <= MAX_CLIP_BYTES:
        return {"error": "Record a short voice command and try again."}

    audio = bytearray()
    try:
        async with asyncio.timeout(15):
            async for chunk in reader:
                if len(audio) + len(chunk) > expected_size:
                    return {"error": "The recording did not transfer correctly. Try again."}
                audio.extend(chunk)
    except Exception:
        return {"error": "The recording did not transfer correctly. Try again."}
    if len(audio) != expected_size:
        return {"error": "The recording did not transfer correctly. Try again."}

    options = {} if language == "auto" else {"language": language}
    if language == "si":
        options["prompt"] = "කප්රුක, තෑගි, මල්, කේක්, රුපියල්, ඇණවුම්, බෙදාහැරීම."

    try:
        async with AsyncGroq(api_key=settings.groq_api_key, timeout=20, max_retries=0) as groq:
            transcription = await groq.audio.transcriptions.create(
                file=(f"command.{extension}", bytes(audio), mime_type),
                model=settings.groq_stt_model,
                temperature=0,
                **options,
            )
    except Exception as exc:
        log.warning(f"Voice transcription failed: {type(exc).__name__}")
        return {"error": "Could not transcribe the recording. Try again."}

    text = transcription.text.strip()
    # Allow English product names and order IDs alongside Sinhala.
    if language == "si" and any(
        char.isalpha() and not unicodedata.name(char, "").startswith(("SINHALA ", "LATIN "))
        for char in text
    ):
        return {"error": "Could not recognize Sinhala. Try again or change the microphone language."}
    return {"text": text} if text else {"error": "No speech detected. Try again."}
