"""Neuro-Symbolic Legal Verification Skill (Axis 1).

Deterministic formal rule-based constraint solver compiled directly from ICTU regulations:
- **QĐ 488/QĐ-ĐHCNTT&TT (23/03/2026)**: HBKKHT scholarship eligibility, minimum 15 credits,
  no F grade, GPA >= 2.50, ĐRL >= 65, discipline rules, and final-semester CPA >= 3.20.
- **QĐ 580/QĐ-ĐHCNTT&TT (Điều 13)**: Academic warning (>50% semester failed credits, >24
  cumulative failed credits, GPA < 0.80/1.00, CPA < 1.2/1.4/1.6/1.8) & expulsion (>2 consecutive
  or >3 total warnings).
- **QĐ 1117/QĐ-ĐHCNTT&TT (Điều 15)**: Special-mechanism warning (>24 cumulative F credits) &
  expulsion (>2 consecutive warnings).

Detects mathematical/logical contradictions between the Hypothesis Agent's draft conclusion
and formal regulation proofs, returning ``SymbolicVerdict(consistent, proof_trace, violated_rules)``.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from pydantic import BaseModel, Field

from src.agent_skills.academic_calculator_skill import (
    evaluate_academic_warning_ictu,
    evaluate_scholarship_eligibility,
)


class StudentSymbolicState(BaseModel):
    gpa: float | None = None
    cpa: float | None = None
    drl: float | None = None
    failed_credits: float = 0.0
    registered_credits: float | None = None
    cumulative_failed_credits: float = 0.0
    study_year: int = 1
    is_first_semester: bool = False
    consecutive_warnings: int = 0
    total_warnings: int = 0
    is_final_semester: bool = False
    prev_discipline: bool = False
    current_discipline: bool = False
    has_failed_course: bool = False
    program_type: str = "dai_tra"


class SymbolicVerdict(BaseModel):
    consistent: bool = True
    proof_trace: list[str] = Field(default_factory=list)
    violated_rules: list[str] = Field(default_factory=list)
    extracted_state: dict[str, Any] = Field(default_factory=dict)


def _to_float(raw: str) -> float:
    return float(raw.replace(",", "."))


def extract_student_symbolic_state(
    query: str,
    user_profile: dict[str, str] | None = None,
) -> StudentSymbolicState:
    """Extract quantitative student metrics from Vietnamese query + user_profile."""
    text = unicodedata.normalize("NFC", query or "").lower()
    profile = user_profile or {}
    state = StudentSymbolicState(
        program_type=str(profile.get("program_type") or "dai_tra"),
    )

    if profile.get("student_year") and str(profile["student_year"]).isdigit():
        state.study_year = int(profile["student_year"])
    m_year = re.search(r"năm\s*(?:thứ\s*)?([1-5])", text)
    if m_year:
        state.study_year = int(m_year.group(1))

    if any(k in text for k in ("học kỳ đầu", "học kỳ 1 năm 1", "kỳ đầu tiên", "kỳ 1 năm nhất")):
        state.is_first_semester = True
    if any(k in text for k in ("học kỳ cuối", "kỳ cuối khóa", "kỳ tốt nghiệp")):
        state.is_final_semester = True

    m_gpa = re.search(r"(?:gpa|điểm trung bình học kỳ|đtbhk)\s*(?:đạt|là|=|:)?\s*(\d(?:[.,]\d{1,2})?)", text)
    if m_gpa:
        val = _to_float(m_gpa.group(1))
        if 0.0 <= val <= 4.0:
            state.gpa = val

    m_cpa = re.search(r"(?:cpa|tích lũy|đtbtl|toàn khóa)\s*(?:đạt|là|=|:)?\s*(\d(?:[.,]\d{1,2})?)", text)
    if m_cpa:
        val = _to_float(m_cpa.group(1))
        if 0.0 <= val <= 4.0:
            state.cpa = val

    m_drl = re.search(r"(?:đrl|điểm rèn luyện)\s*(?:đạt|là|=|:)?\s*(\d{1,3}(?:[.,]\d)?)", text)
    if m_drl:
        val = _to_float(m_drl.group(1))
        if 0.0 <= val <= 100.0:
            state.drl = val

    m_reg = re.search(r"đăng ký\s*(\d{1,2})\s*(?:tín chỉ|tc)", text)
    if m_reg:
        state.registered_credits = float(m_reg.group(1))

    m_fail = re.search(r"(?:trượt|rớt|không đạt)\s*(\d{1,2})\s*(?:tín chỉ|tc)", text)
    if m_fail:
        state.failed_credits = float(m_fail.group(1))
        if state.failed_credits > 0:
            state.has_failed_course = True

    m_cum_fail = re.search(r"(?:nợ|tồn đọng)\s*(\d{1,2})\s*(?:tín chỉ|tc)", text)
    if m_cum_fail:
        state.cumulative_failed_credits = float(m_cum_fail.group(1))
        if state.cumulative_failed_credits > 0:
            state.has_failed_course = True

    if any(k in text for k in ("điểm f", "bị f", "trượt 1 môn", "trượt môn", "có môn không đạt")) and not any(
        neg in text for neg in ("không có điểm f", "không bị điểm f", "không trượt môn nào")
    ):
        state.has_failed_course = True

    m_consec = re.search(r"cảnh báo\s*(?:học tập|học vụ)?\s*(\d)\s*(?:lần|kỳ|học kỳ)\s*liên tiếp", text)
    if m_consec:
        state.consecutive_warnings = int(m_consec.group(1))

    m_tot_w = re.search(r"(?:tổng|đã bị)\s*cảnh báo\s*(\d)\s*lần", text)
    if m_tot_w:
        state.total_warnings = int(m_tot_w.group(1))

    if any(k in text for k in ("kỷ luật kỳ trước", "cảnh cáo học kỳ trước", "bị cảnh cáo kỳ trước")):
        state.prev_discipline = True
    if any(k in text for k in ("bị khiển trách", "bị kỷ luật", "vi phạm kỷ luật")) and not any(
        neg in text for neg in ("không bị kỷ luật", "không vi phạm kỷ luật")
    ):
        state.current_discipline = True

    return state


def _claims_positive(answer_low: str, pos_patterns: tuple[str, ...], neg_patterns: tuple[str, ...]) -> bool | None:
    """Detect whether draft answer asserts a positive or negative conclusion (None if ambiguous)."""
    if any(p in answer_low for p in neg_patterns):
        return False
    if any(p in answer_low for p in pos_patterns):
        return True
    return None


def verify_hypothesis_symbolically(
    query: str,
    hypothesis_answer: str,
    user_profile: dict[str, str] | None = None,
    student_state: StudentSymbolicState | None = None,
) -> SymbolicVerdict:
    """Formally verify draft hypothesis against compiled ICTU legal rules (QĐ 488, QĐ 580, QĐ 1117)."""
    q_low = unicodedata.normalize("NFC", query or "").lower()
    ans_low = unicodedata.normalize("NFC", hypothesis_answer or "").lower()
    st = student_state or extract_student_symbolic_state(query, user_profile=user_profile)

    proof_trace: list[str] = []
    violated_rules: list[str] = []

    # 1. Scholarship Verification (QĐ 488/QĐ-ĐHCNTT&TT)
    is_scholarship_q = any(k in q_low for k in ("học bổng", "hbkkht", "hb kkht"))
    if is_scholarship_q and (st.gpa is not None or st.drl is not None):
        sch = evaluate_scholarship_eligibility(
            semester_gpa_4=st.gpa if st.gpa is not None else 3.0,
            drl_score=st.drl if st.drl is not None else 70.0,
            registered_credits=st.registered_credits if st.registered_credits is not None else 15.0,
            has_failed_course=st.has_failed_course,
            has_disciplinary_action=st.current_discipline,
            prev_semester_warning_discipline=st.prev_discipline,
            is_final_semester=st.is_final_semester,
            cumulative_gpa_first_attempt_4=st.cpa,
        )
        proof_trace.append(
            f"[QĐ 488 Solver] eligible={sch['eligible']}, tier={sch['tier']}, blockers={sch['blockers']}"
        )
        draft_says_eligible = _claims_positive(
            ans_low,
            pos_patterns=("đủ điều kiện nhận học bổng", "đủ điều kiện xét học bổng", "đủ điều kiện hưởng học bổng", "được xét học bổng", "đạt học bổng"),
            neg_patterns=("không đủ điều kiện", "chưa đủ điều kiện", "không được xét học bổng", "không đạt học bổng"),
        )
        if draft_says_eligible is True and not sch["eligible"]:
            violated_rules.append(
                f"Mâu thuẫn QĐ 488: Giả thuyết kết luận ĐỦ điều kiện học bổng nhưng Solver chứng minh KHÔNG ĐỦ ({'; '.join(sch['blockers'])})."
            )
        elif draft_says_eligible is False and sch["eligible"]:
            violated_rules.append(
                f"Mâu thuẫn QĐ 488: Giả thuyết kết luận KHÔNG ĐỦ điều kiện học bổng nhưng Solver chứng minh ĐỦ (Xếp loại dự kiến: {sch['tier']})."
            )

    # 2. Academic Warning & Expulsion Verification (QĐ 580 Điều 13 & QĐ 1117 Điều 15)
    is_warning_q = any(k in q_low for k in ("cảnh báo", "buộc thôi học", "xử lý học vụ", "xử lý học tập"))
    has_academic_metrics = (
        st.gpa is not None
        or st.cpa is not None
        or st.failed_credits > 0
        or st.cumulative_failed_credits > 0
        or st.consecutive_warnings > 0
        or st.total_warnings > 0
    )
    if is_warning_q and has_academic_metrics:
        warn = evaluate_academic_warning_ictu(
            semester_gpa_4=st.gpa,
            cumulative_gpa_4=st.cpa,
            study_year=st.study_year,
            semester_failed_credits=st.failed_credits,
            semester_registered_credits=st.registered_credits,
            cumulative_failed_credits=st.cumulative_failed_credits,
            is_first_semester=st.is_first_semester,
            consecutive_warnings=st.consecutive_warnings,
            total_warnings=st.total_warnings,
            program_type=st.program_type,
        )
        proof_trace.append(
            f"[QĐ 580/1117 Solver] is_warned={warn['is_warned']}, is_expelled={warn['is_expelled']}, "
            f"reasons={warn['triggered_reasons'] + warn['expulsion_reasons']}"
        )

        if "cảnh báo" in q_low:
            draft_says_warned = _claims_positive(
                ans_low,
                pos_patterns=("bị cảnh báo học tập", "bị cảnh báo kết quả học tập", "thuộc diện cảnh báo"),
                neg_patterns=("không bị cảnh báo", "chưa bị cảnh báo", "không thuộc diện cảnh báo"),
            )
            if draft_says_warned is False and warn["is_warned"]:
                violated_rules.append(
                    f"Mâu thuẫn QĐ 580/1117: Giả thuyết kết luận KHÔNG bị cảnh báo nhưng Solver chứng minh CÓ cảnh báo ({'; '.join(warn['triggered_reasons'])})."
                )
            elif draft_says_warned is True and not warn["is_warned"]:
                violated_rules.append(
                    "Mâu thuẫn QĐ 580/1117: Giả thuyết kết luận BỊ cảnh báo nhưng các chỉ số sinh viên chưa vi phạm ngưỡng cảnh báo."
                )

        if "buộc thôi học" in q_low and (st.consecutive_warnings > 0 or st.total_warnings > 0):
            draft_says_expelled = _claims_positive(
                ans_low,
                pos_patterns=("bị buộc thôi học", "thuộc diện buộc thôi học"),
                neg_patterns=("không bị buộc thôi học", "chưa bị buộc thôi học"),
            )
            if draft_says_expelled is False and warn["is_expelled"]:
                violated_rules.append(
                    f"Mâu thuẫn QĐ 580/1117: Giả thuyết kết luận KHÔNG bị buộc thôi học nhưng Solver chứng minh CÓ ({'; '.join(warn['expulsion_reasons'])})."
                )

    return SymbolicVerdict(
        consistent=len(violated_rules) == 0,
        proof_trace=proof_trace,
        violated_rules=violated_rules,
        extracted_state=st.model_dump(),
    )
