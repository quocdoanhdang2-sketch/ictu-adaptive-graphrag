"""Omnichannel Webhook Gateway for Zalo OA, Telegram Bot, and Voice Chat (Axis 3).

Provides FastAPI routes mounted onto ``src/app/api.py``:
- ``POST /webhooks/zalo``: Optional HMAC-SHA256 verification via ``ZALO_OA_SECRET``,
  parses ``user_send_text`` payloads, invokes the GraphRAG runner, and returns Zalo OA JSON.
- ``POST /webhooks/telegram``: Parses Telegram ``Update.message.text`` payloads and returns
  formatted answers with compact citations.
- ``POST /api/voice/chat``: Accepts transcribed text or base64 audio via pluggable
  ``VoiceTranscriber`` (stub default + Whisper hook).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, Field

from src.app.escalation_store import EscalationStore


class VoiceTranscriber(ABC):
    """Pluggable ASR interface for Vietnamese student voice queries."""

    @abstractmethod
    def transcribe(self, audio_bytes: bytes, language: str = "vi") -> str:
        """Convert raw audio bytes to Vietnamese text."""


class StubVoiceTranscriber(VoiceTranscriber):
    """Offline-safe default transcriber decoding UTF-8 mock payloads or returning a clear prompt."""

    def transcribe(self, audio_bytes: bytes, language: str = "vi") -> str:
        try:
            decoded = audio_bytes.decode("utf-8").strip()
            if decoded and decoded.isprintable():
                return decoded
        except UnicodeDecodeError:
            pass
        return "[Audio received — configure WhisperVoiceTranscriber with OPENAI_API_KEY/local whisper for live ASR]"


class WhisperVoiceTranscriber(VoiceTranscriber):
    """Hook ready for OpenAI Whisper / faster-whisper live audio transcription."""

    def __init__(self, model_name: str = "whisper-1") -> None:
        self.model_name = model_name

    def transcribe(self, audio_bytes: bytes, language: str = "vi") -> str:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for WhisperVoiceTranscriber.")
        import io

        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        buf = io.BytesIO(audio_bytes)
        buf.name = "query.wav"
        resp = client.audio.transcriptions.create(model=self.model_name, file=buf, language=language)
        return str(getattr(resp, "text", "") or "").strip()


class VoiceChatRequest(BaseModel):
    transcript: str | None = Field(default=None, description="Văn bản đã phiên âm (nếu client tự STT).")
    audio_base64: str | None = Field(default=None, description="Chuỗi âm thanh mã hóa base64.")
    session_id: str = Field(default="voice_default")
    user_profile: dict[str, str] = Field(default_factory=dict)


def verify_zalo_mac(raw_body: bytes, signature: str | None, secret: str) -> bool:
    """Verify Zalo OA HMAC-SHA256 webhook signature when ``ZALO_OA_SECRET`` is configured."""
    if not secret:
        return True
    if not signature:
        return False
    expected = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    cleaned = signature.strip().removeprefix("mac=").lower()
    return hmac.compare_digest(expected.lower(), cleaned)


def _format_compact_reply(answer: str, citations: list[str], max_len: int = 1800) -> str:
    text = (answer or "").strip()
    if citations:
        cite_str = "\nNguồn: " + "; ".join(citations[:3])
        if len(text) + len(cite_str) <= max_len:
            text += cite_str
    return text[:max_len]


def build_webhooks_router(
    chat_runner: Callable[[str, str, dict[str, str]], dict[str, Any]],
    transcriber: VoiceTranscriber | None = None,
    escalation_store: EscalationStore | None = None,
) -> APIRouter:
    """Create a FastAPI APIRouter for Zalo OA, Telegram Bot, and Voice Chat."""
    router = APIRouter(tags=["Omnichannel Webhooks"])
    active_transcriber = transcriber or StubVoiceTranscriber()

    def _answer_with_faq_first(query: str, session_id: str, user_profile: dict[str, str]) -> dict[str, Any]:
        if escalation_store is not None:
            faq = escalation_store.lookup_verified_faq(query)
            if faq is not None:
                return {
                    "final_answer": f"[FAQ đã được {faq['officer_name']} xác thực]\n{faq['official_answer']}",
                    "citations": faq.get("citations") or [f"Verified FAQ {faq['faq_id']}"],
                    "strategy": "VERIFIED_FAQ",
                    "confidence_score": 1.0,
                }
        return chat_runner(query, session_id, user_profile)

    @router.post("/webhooks/zalo")
    async def zalo_webhook(
        request: Request,
        x_zevent_signature: str | None = Header(default=None, alias="X-ZEvent-Signature"),
    ) -> dict[str, Any]:
        raw_body = await request.body()
        secret = os.getenv("ZALO_OA_SECRET", "").strip()
        if secret and not verify_zalo_mac(raw_body, x_zevent_signature, secret):
            raise HTTPException(status_code=401, detail="Invalid Zalo OA MAC signature.")

        payload: dict[str, Any] = await request.json()
        event_name = str(payload.get("event_name") or "")
        sender_id = str((payload.get("sender") or {}).get("id") or "zalo_anonymous")
        msg_text = str((payload.get("message") or {}).get("text") or "").strip()

        if event_name != "user_send_text" or not msg_text:
            return {"status": "ignored", "event_name": event_name}

        result = _answer_with_faq_first(msg_text, f"zalo_{sender_id}", {})
        reply_text = _format_compact_reply(
            str(result.get("final_answer") or ""),
            list(result.get("citations") or []),
        )
        return {
            "recipient": {"user_id": sender_id},
            "message": {"text": reply_text},
            "metadata": {
                "channel": "zalo_oa",
                "strategy": result.get("strategy", "HYBRID_SEARCH"),
                "confidence_score": float(result.get("confidence_score", 0.0)),
            },
        }

    @router.post("/webhooks/telegram")
    async def telegram_webhook(payload: dict[str, Any]) -> dict[str, Any]:
        message = payload.get("message") or {}
        chat_id = (message.get("chat") or {}).get("id")
        text = str(message.get("text") or "").strip()

        if chat_id is None or not text:
            return {"ok": True, "status": "ignored"}

        result = _answer_with_faq_first(text, f"tg_{chat_id}", {})
        citations = list(result.get("citations") or [])
        reply_text = _format_compact_reply(str(result.get("final_answer") or ""), citations)
        return {
            "method": "sendMessage",
            "chat_id": chat_id,
            "text": reply_text,
            "citations": citations[:4],
            "strategy": result.get("strategy", "HYBRID_SEARCH"),
            "confidence_score": float(result.get("confidence_score", 0.0)),
        }

    @router.post("/api/voice/chat")
    async def voice_chat(req: VoiceChatRequest) -> dict[str, Any]:
        transcript = (req.transcript or "").strip()
        if not transcript and req.audio_base64:
            try:
                audio_bytes = base64.b64decode(req.audio_base64)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid base64 audio: {exc}") from exc
            transcript = active_transcriber.transcribe(audio_bytes, language="vi").strip()

        if not transcript:
            raise HTTPException(status_code=400, detail="Provide either 'transcript' or 'audio_base64'.")

        result = _answer_with_faq_first(transcript, req.session_id, req.user_profile)
        return {
            "session_id": req.session_id,
            "transcript": transcript,
            "final_answer": str(result.get("final_answer") or ""),
            "citations": list(result.get("citations") or []),
            "strategy": str(result.get("strategy", "HYBRID_SEARCH")),
            "confidence_score": float(result.get("confidence_score", 0.0)),
        }

    return router
