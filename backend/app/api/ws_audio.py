"""WebSocket endpoint for real-time audio streaming and deepfake detection."""

from __future__ import annotations

import json
import logging
import time

import numpy as np
from fastapi import (
    APIRouter,
    Depends,
    Query,
    WebSocket,
    WebSocketDisconnect,
    WebSocketException,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession

from app.audio.inference import get_inference_service, AASIST_MAX_LEN, AASIST_SAMPLE_RATE
from app.api.auth import AuthError, resolve_access_token
from app.core.config import get_settings
from app.db.models import AudioAnomalyEvent, User
from app.db.session import get_db

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ws", tags=["audio"])

_settings = get_settings()


async def authenticate_websocket(websocket: WebSocket, db: AsyncSession) -> User:
    """Authenticate the WebSocket handshake with `Authorization: Bearer <access token>`.

    The token is deliberately NOT accepted in the URL: URLs end up in proxy and server logs.
    """
    scheme, _, token = websocket.headers.get("authorization", "").partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Missing credentials")
        raise WebSocketException(code=status.WS_1008_POLICY_VIOLATION, reason="Missing credentials")

    try:
        return await resolve_access_token(token, db)
    except AuthError as exc:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason=exc.detail)
        raise WebSocketException(code=status.WS_1008_POLICY_VIOLATION, reason=exc.detail) from None


@router.websocket("/audio")
async def websocket_audio(
    websocket: WebSocket,
    session_id: str = Query(..., description="Unique session identifier"),
    sample_rate: int = Query(16000, ge=8000, le=48000, description="Audio sample rate"),
    db: AsyncSession = Depends(get_db),
) -> None:
    """WebSocket endpoint for real-time audio streaming and deepfake detection.

    Client sends raw PCM audio chunks (binary), server returns anomaly scores
    when a fixed 64600-sample (~4.04s at 16kHz) window is accumulated.

    Authentication: send the access token in the `Authorization: Bearer <token>` header of
    the WebSocket handshake (not in the URL).

    Query Parameters:
        session_id: Unique session identifier for this call/stream
        sample_rate: Audio sample rate (8000-48000)

    Message Format (Server -> Client):
        {
            "type": "score",
            "chunk_index": 0,
            "anomaly_score": 0.123,
            "is_high_risk": false,
            "threshold": 0.75,
            "processing_time_ms": 12.5,
            "timestamp": "2025-01-15T10:30:00Z"
        }
    """
    user = await authenticate_websocket(websocket, db)
    await websocket.accept()

    inference_service = get_inference_service()
    chunk_index = 0
    audio_buffer = np.array([], dtype=np.float32)

    logger.info(
        "Audio WebSocket connected: user=%s, session=%s, sr=%d, window_samples=%d",
        user.id,
        session_id,
        sample_rate,
        AASIST_MAX_LEN,
    )

    try:
        while True:
            # Receive binary audio chunk (int16 PCM)
            data = await websocket.receive_bytes()

            # Convert to float32 [-1, 1]
            chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0

            # Resample if needed
            if sample_rate != AASIST_SAMPLE_RATE:
                import librosa
                chunk = librosa.resample(chunk, orig_sr=sample_rate, target_sr=AASIST_SAMPLE_RATE)

            # Accumulate audio data
            audio_buffer = np.concatenate([audio_buffer, chunk])

            # Process when we have enough samples for a full window
            while len(audio_buffer) >= AASIST_MAX_LEN:
                # Take exactly one window
                window = audio_buffer[:AASIST_MAX_LEN]
                audio_buffer = audio_buffer[AASIST_MAX_LEN:]

                # Run inference
                result = inference_service.infer(window, sr=AASIST_SAMPLE_RATE)
                logger.info(
                    "window %d: score=%.3f input_rms=%.4f (about 0.0 = silence, 0.02-0.1 = speech)",
                    chunk_index,
                    result.anomaly_score,
                    float(np.sqrt(np.mean(window**2))),
                )

                # Persist to database
                event = AudioAnomalyEvent(
                    user_id=user.id,
                    session_id=session_id,
                    chunk_index=chunk_index,
                    anomaly_score=result.anomaly_score,
                    threshold=result.threshold,
                    is_high_risk=result.is_high_risk,
                )
                db.add(event)
                await db.commit()

                # Send score back to client
                response = {
                    "type": "score",
                    "chunk_index": chunk_index,
                    "anomaly_score": result.anomaly_score,
                    "is_high_risk": result.is_high_risk,
                    "threshold": result.threshold,
                    "processing_time_ms": result.processing_time_ms,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                await websocket.send_text(json.dumps(response))

                chunk_index += 1

    except WebSocketDisconnect:
        logger.info("Audio WebSocket disconnected: user=%s, session=%s", user.id, session_id)
    except Exception as e:
        logger.exception("Audio WebSocket error: %s", e)
        try:
            await websocket.close(code=status.WS_1011_INTERNAL_ERROR, reason=str(e))
        except Exception:
            pass
    finally:
        # Process any remaining audio in buffer if it's a full window
        if len(audio_buffer) >= AASIST_MAX_LEN:
            window = audio_buffer[:AASIST_MAX_LEN]
            result = inference_service.infer(window, sr=AASIST_SAMPLE_RATE)
            event = AudioAnomalyEvent(
                user_id=user.id,
                session_id=session_id,
                chunk_index=chunk_index,
                anomaly_score=result.anomaly_score,
                threshold=result.threshold,
                is_high_risk=result.is_high_risk,
            )
            db.add(event)
            await db.commit()