"""Student Portal / SIS Adapter for Personalized ICTU Academic Advisory (Axis 3).

Provides:
- ``BaseSISClient`` abstract interface.
- ``MockSISClient`` backed by local JSON or built-in sample ICTU student transcripts.
- ``HttpSISClient`` ready for live ICTU SSO / SIS REST API via ``SIS_API_BASE_URL`` & ``SIS_API_TOKEN``.
- ``build_personalized_advisory_context(student_record)`` computing graduation gap,
  warning/expulsion risk, and scholarship status to inject into ``AgentState``.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from src.agent_skills.academic_calculator_skill import (
    evaluate_academic_warning_ictu,
    evaluate_scholarship_eligibility,
)


class StudentAcademicRecord(BaseModel):
    student_id: str
    program_type: str = "cơ chế đặc thù"
    cohort: str = "K23"
    student_year: int = 2
    semester_gpa: float = 0.0
    cumulative_cpa: float = 0.0
    drl_score: float = 70.0
    registered_credits: float = 16.0
    failed_credits: float = 0.0
    cumulative_failed_credits: float = 0.0
    total_credits_earned: float = 0.0
    required_graduation_credits: float = 120.0
    warning_history: list[str] = Field(default_factory=list)
    english_cert_status: str = "chưa đạt"


DEFAULT_MOCK_STUDENTS: dict[str, dict[str, Any]] = {
    "DTC235100001": {
        "student_id": "DTC235100001",
        "program_type": "cơ chế đặc thù",
        "cohort": "K23",
        "student_year": 2,
        "semester_gpa": 0.90,
        "cumulative_cpa": 1.35,
        "drl_score": 82.0,
        "registered_credits": 16.0,
        "failed_credits": 9.0,
        "cumulative_failed_credits": 18.0,
        "total_credits_earned": 45.0,
        "required_graduation_credits": 120.0,
        "warning_history": ["HK1_2024-2025"],
        "english_cert_status": "chưa đạt",
    },
    "DTC225100002": {
        "student_id": "DTC225100002",
        "program_type": "đại trà",
        "cohort": "K22",
        "student_year": 3,
        "semester_gpa": 3.45,
        "cumulative_cpa": 3.30,
        "drl_score": 88.0,
        "registered_credits": 18.0,
        "failed_credits": 0.0,
        "cumulative_failed_credits": 0.0,
        "total_credits_earned": 86.0,
        "required_graduation_credits": 120.0,
        "warning_history": [],
        "english_cert_status": "đạt B1",
    },
    "DTC215100003": {
        "student_id": "DTC215100003",
        "program_type": "đại trà",
        "cohort": "K21",
        "student_year": 4,
        "semester_gpa": 2.85,
        "cumulative_cpa": 2.92,
        "drl_score": 78.0,
        "registered_credits": 15.0,
        "failed_credits": 0.0,
        "cumulative_failed_credits": 3.0,
        "total_credits_earned": 112.0,
        "required_graduation_credits": 120.0,
        "warning_history": [],
        "english_cert_status": "chưa nộp chứng chỉ B1",
    },
}


class BaseSISClient(ABC):
    """Abstract interface for fetching ICTU Student Information System records."""

    @abstractmethod
    def get_student_record(self, student_id: str) -> StudentAcademicRecord | None:
        """Fetch an academic transcript record for ``student_id``."""


class MockSISClient(BaseSISClient):
    """Offline mock SIS client reading from a JSON file or built-in ICTU sample records."""

    def __init__(self, mock_json_path: Path | None = None) -> None:
        self._records: dict[str, StudentAcademicRecord] = {}
        raw_map: dict[str, Any] = dict(DEFAULT_MOCK_STUDENTS)
        if mock_json_path is not None and mock_json_path.exists():
            loaded = json.loads(mock_json_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                for item in loaded:
                    if isinstance(item, dict) and item.get("student_id"):
                        raw_map[str(item["student_id"]).upper()] = item
            elif isinstance(loaded, dict):
                for k, v in loaded.items():
                    raw_map[str(k).upper()] = v
        for sid, data in raw_map.items():
            self._records[sid.upper()] = StudentAcademicRecord.model_validate(data)

    def get_student_record(self, student_id: str) -> StudentAcademicRecord | None:
        return self._records.get((student_id or "").strip().upper())


class HttpSISClient(BaseSISClient):
    """HTTP SSO/SIS adapter ready to plug into live ICTU Student Portal API."""

    def __init__(
        self,
        base_url: str | None = None,
        api_token: str | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.base_url = (base_url or os.getenv("SIS_API_BASE_URL") or "").rstrip("/")
        self.api_token = (api_token or os.getenv("SIS_API_TOKEN") or "").strip()
        self.timeout = timeout

    def get_student_record(self, student_id: str) -> StudentAcademicRecord | None:
        if not self.base_url or not student_id.strip():
            return None
        headers = {"Accept": "application/json"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        url = f"{self.base_url}/students/{student_id.strip()}/academic-record"
        with httpx.Client(timeout=self.timeout, verify=True, headers=headers) as client:
            resp = client.get(url)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return StudentAcademicRecord.model_validate(resp.json())


def get_sis_client(mock_json_path: Path | None = None) -> BaseSISClient:
    """Return ``HttpSISClient`` when ``SIS_API_BASE_URL`` is configured, else ``MockSISClient``."""
    if os.getenv("SIS_API_BASE_URL", "").strip():
        return HttpSISClient()
    return MockSISClient(mock_json_path=mock_json_path)


def build_personalized_advisory_context(record: StudentAcademicRecord) -> dict[str, Any]:
    """Compute graduation gap, warning/expulsion risk, and scholarship eligibility for ``AgentState``."""
    credits_remaining = max(0.0, round(record.required_graduation_credits - record.total_credits_earned, 1))
    consecutive_warnings = len(record.warning_history)

    warn = evaluate_academic_warning_ictu(
        semester_gpa_4=record.semester_gpa,
        cumulative_gpa_4=record.cumulative_cpa,
        study_year=record.student_year,
        semester_failed_credits=record.failed_credits,
        semester_registered_credits=record.registered_credits,
        cumulative_failed_credits=record.cumulative_failed_credits,
        consecutive_warnings=consecutive_warnings + (1 if record.failed_credits > 0 else 0),
        total_warnings=consecutive_warnings,
        program_type=record.program_type,
    )
    scholarship = evaluate_scholarship_eligibility(
        semester_gpa_4=record.semester_gpa,
        drl_score=record.drl_score,
        registered_credits=record.registered_credits,
        has_failed_course=record.failed_credits > 0,
    )

    user_profile = {
        "student_id": record.student_id,
        "program_type": record.program_type,
        "cohort": record.cohort,
        "student_year": str(record.student_year),
    }

    notes: list[str] = [
        (
            f"Hồ sơ SIS sinh viên {record.student_id} (Khóa {record.cohort}, Năm {record.student_year}, "
            f"Hệ {record.program_type}): GPA kỳ={record.semester_gpa:.2f}, CPA={record.cumulative_cpa:.2f}, "
            f"ĐRL={record.drl_score:.0f}, Tín chỉ tích lũy={record.total_credits_earned:.0f}/"
            f"{record.required_graduation_credits:.0f} (còn thiếu {credits_remaining:.0f} TC), "
            f"Chuẩn đầu ra tiếng Anh: {record.english_cert_status}."
        )
    ]
    if warn["is_warned"]:
        notes.append("Cảnh báo học vụ từ SIS: CÓ NGUY CƠ CẢNH BÁO — " + "; ".join(warn["triggered_reasons"]))
    else:
        notes.append("Cảnh báo học vụ từ SIS: Học lực hiện tại an toàn, không chạm ngưỡng cảnh báo.")
    if warn["is_expelled"]:
        notes.append("Nguy cơ buộc thôi học: " + "; ".join(warn["expulsion_reasons"]))
    if scholarship["eligible"]:
        notes.append(f"Học bổng KKHT (QĐ 488): ĐỦ ĐIỀU KIỆN dự kiến loại {scholarship['tier']}.")
    else:
        notes.append("Học bổng KKHT (QĐ 488): CHƯA ĐỦ ĐIỀU KIỆN — " + "; ".join(scholarship["blockers"]))

    return {
        "user_profile": user_profile,
        "calculation_notes": notes,
        "advisory_summary": {
            "student_id": record.student_id,
            "credits_remaining": credits_remaining,
            "english_cert_status": record.english_cert_status,
            "is_warned": warn["is_warned"],
            "is_expelled": warn["is_expelled"],
            "scholarship_eligible": scholarship["eligible"],
            "scholarship_tier": scholarship["tier"],
        },
    }
