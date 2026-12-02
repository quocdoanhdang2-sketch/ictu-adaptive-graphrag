"""Unit Tests for Axis 3 (SIS Advisor, Omnichannel Webhooks & Escalation -> Verified FAQ)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.app import api as api_module
from src.app.escalation_store import EscalationStore
from src.app.webhooks import build_webhooks_router
from src.integrations.sis_adapter import (
    MockSISClient,
    build_personalized_advisory_context,
)


def test_sis_adapter_and_advise_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    sis = MockSISClient()
    rec_warn = sis.get_student_record("DTC235100001")
    assert rec_warn is not None
    ctx = build_personalized_advisory_context(rec_warn)
    assert ctx["advisory_summary"]["is_warned"] is True
    assert ctx["advisory_summary"]["credits_remaining"] == 75.0
    assert ctx["user_profile"]["cohort"] == "K23"

    rec_good = sis.get_student_record("DTC225100002")
    assert rec_good is not None
    ctx_good = build_personalized_advisory_context(rec_good)
    assert ctx_good["advisory_summary"]["is_warned"] is False
    assert ctx_good["advisory_summary"]["scholarship_eligible"] is True
    assert ctx_good["advisory_summary"]["scholarship_tier"] == "Giỏi"

    monkeypatch.setitem(api_module._APP_STATE, "sis_client", sis)
    monkeypatch.setitem(api_module._APP_STATE, "workflow", None)
    client = TestClient(api_module.app)
    resp = client.post(
        "/api/advise",
        json={"student_id": "DTC235100001", "query": "Em có nguy cơ bị cảnh báo học tập không?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["advisory_summary"]["is_warned"] is True
    assert data["user_profile"]["student_id"] == "DTC235100001"
    assert len(data["calculation_notes"]) >= 2

    resp_404 = client.post("/api/advise", json={"student_id": "UNKNOWN_ID", "query": "test"})
    assert resp_404.status_code == 404


def test_omnichannel_zalo_telegram_and_voice_webhooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = EscalationStore(db_path=tmp_path / "esc.sqlite")

    def _mock_runner(query: str, session_id: str, profile: dict[str, str]) -> dict[str, Any]:
        return {
            "final_answer": f"Trả lời ICTU cho: {query}",
            "citations": ["QĐ 488/QĐ-ĐHCNTT&TT - Điều 6"],
            "strategy": "HYBRID_SEARCH",
            "confidence_score": 0.91,
        }

    test_app = FastAPI()
    test_app.include_router(build_webhooks_router(chat_runner=_mock_runner, escalation_store=store))
    client = TestClient(test_app)

    # 1. Zalo OA with MAC verification
    secret = "ictu_zalo_test_secret"
    monkeypatch.setenv("ZALO_OA_SECRET", secret)
    zalo_payload = {
        "event_name": "user_send_text",
        "sender": {"id": "u_12345"},
        "message": {"text": "Điều kiện học bổng KKHT là gì?"},
    }
    raw_bytes = json.dumps(zalo_payload).encode("utf-8")
    valid_sig = hmac.new(secret.encode("utf-8"), raw_bytes, hashlib.sha256).hexdigest()

    bad_resp = client.post("/webhooks/zalo", content=raw_bytes, headers={"X-ZEvent-Signature": "bad_sig"})
    assert bad_resp.status_code == 401

    ok_resp = client.post("/webhooks/zalo", content=raw_bytes, headers={"X-ZEvent-Signature": f"mac={valid_sig}"})
    assert ok_resp.status_code == 200
    zalo_out = ok_resp.json()
    assert zalo_out["recipient"]["user_id"] == "u_12345"
    assert "QĐ 488" in zalo_out["message"]["text"]

    # 2. Telegram webhook
    tg_resp = client.post(
        "/webhooks/telegram",
        json={"message": {"chat": {"id": 998877}, "text": "Thang điểm chữ ICTU?"}},
    )
    assert tg_resp.status_code == 200
    tg_out = tg_resp.json()
    assert tg_out["chat_id"] == 998877
    assert tg_out["method"] == "sendMessage"
    assert len(tg_out["citations"]) == 1

    # 3. Voice chat (base64 audio via StubVoiceTranscriber)
    audio_b64 = base64.b64encode("Mức học phí tín chỉ là bao nhiêu?".encode()).decode("ascii")
    v_resp = client.post("/api/voice/chat", json={"audio_base64": audio_b64, "session_id": "v1"})
    assert v_resp.status_code == 200
    v_out = v_resp.json()
    assert "Mức học phí tín chỉ" in v_out["transcript"]
    assert "Trả lời ICTU" in v_out["final_answer"]


def test_escalation_to_verified_faq_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = EscalationStore(db_path=tmp_path / "escalations.sqlite")
    monkeypatch.setitem(api_module._APP_STATE, "escalation_store", store)
    client = TestClient(api_module.app)

    # 1. Create low-confidence ticket
    c_resp = client.post(
        "/api/escalations",
        json={
            "query": "Thủ tục bảo lưu kết quả khi đi nghĩa vụ quân sự cần giấy tờ gì?",
            "bot_answer": "Honest Fallback",
            "confidence_score": 0.25,
            "retrieved_chunks": [{"node_id": "ICTU_135_D15_K3", "breadcrumb": "[135 > Đ15 > K3]", "content": "..."}],
            "student_id": "DTC235100001",
        },
    )
    assert c_resp.status_code == 200
    ticket_id = c_resp.json()["ticket_id"]
    assert ticket_id.startswith("ESC-")

    # 2. List open tickets
    l_resp = client.get("/api/escalations", params={"status": "open"})
    assert l_resp.status_code == 200
    assert l_resp.json()["count"] == 1

    # 3. Officer resolves ticket -> automatically indexes Verified FAQ
    r_resp = client.post(
        f"/api/escalations/{ticket_id}/resolve",
        json={
            "official_answer": "Sinh viên nộp đơn xin bảo lưu kèm lệnh gọi nhập ngũ bản sao công chứng tại Phòng Đào tạo.",
            "officer_name": "Chuyên viên Phòng Đào tạo ICTU",
            "citations": ["QĐ 135/QĐ-ĐHTN - Điều 15, Khoản 3"],
        },
    )
    assert r_resp.status_code == 200
    assert r_resp.json()["status"] == "resolved"
    assert r_resp.json()["faq_id"].startswith("FAQ-")

    # 4. Subsequent query hits Verified FAQ immediately
    faq_hit = store.lookup_verified_faq("Thủ tục bảo lưu kết quả khi đi nghĩa vụ quân sự cần giấy tờ gì?")
    assert faq_hit is not None
    assert "lệnh gọi nhập ngũ" in faq_hit["official_answer"]
    assert faq_hit["match_score"] == 1.0
