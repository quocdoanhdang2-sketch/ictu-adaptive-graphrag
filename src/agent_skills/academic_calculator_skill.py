"""Academic Calculator Skill: Deterministic Python calculations for ICTU academic rules.

Covers standard Vietnam / ICTU credit-based training formulas:
- 10-point <-> 4-point scale conversion (A/B+/B/C+/C/D+/D/F).
- Weighted GPA / CPA computation.
- Credit debt ratio & failed-credit calculations.
- Training score (Điểm rèn luyện — ĐRL) classification.
- ICTU Academic Warning (Cảnh báo học tập) & Scholarship (HBKKHT) eligibility check.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

# Standard ICTU / MOET Circular 08/2021/TT-BGDĐT 10 -> 4 grading scale
GRADE_SCALE_10_TO_4: list[tuple[float, str, float]] = [
    (8.5, "A", 4.0),
    (8.0, "B+", 3.5),
    (7.0, "B", 3.0),
    (6.5, "C+", 2.5),
    (5.5, "C", 2.0),
    (5.0, "D+", 1.5),
    (4.0, "D", 1.0),
    (0.0, "F", 0.0),
]


class CourseGrade(BaseModel):
    credits: float = Field(gt=0)
    score_10: float = Field(ge=0.0, le=10.0)


def convert_10_to_4(score_10: float) -> dict[str, Any]:
    """Convert a 10-point score to letter grade and 4-point GPA value."""
    if not (0.0 <= score_10 <= 10.0):
        raise ValueError("score_10 must be between 0.0 and 10.0")
    rounded = round(score_10, 1)
    for threshold, letter, gpa4 in GRADE_SCALE_10_TO_4:
        if rounded >= threshold:
            return {"score_10": rounded, "letter_grade": letter, "score_4": gpa4, "passed": gpa4 >= 1.0}
    return {"score_10": rounded, "letter_grade": "F", "score_4": 0.0, "passed": False}


def convert_4_to_10_approx(gpa_4: float) -> dict[str, Any]:
    """Estimate equivalent 10-point range and academic rank from a 4-point GPA/CPA."""
    if not (0.0 <= gpa_4 <= 4.0):
        raise ValueError("gpa_4 must be between 0.0 and 4.0")
    if gpa_4 >= 3.6:
        rank, range_10 = "Xuất sắc", "9.0 - 10.0"
    elif gpa_4 >= 3.2:
        rank, range_10 = "Giỏi", "8.0 - 8.9"
    elif gpa_4 >= 2.5:
        rank, range_10 = "Khá", "7.0 - 7.9"
    elif gpa_4 >= 2.0:
        rank, range_10 = "Trung bình", "5.5 - 6.9"
    elif gpa_4 >= 1.0:
        rank, range_10 = "Yếu", "4.0 - 5.4"
    else:
        rank, range_10 = "Kém", "< 4.0"
    return {"gpa_4": round(gpa_4, 2), "rank": rank, "approx_range_10": range_10}


def calculate_gpa(courses: list[CourseGrade | dict[str, float]]) -> dict[str, Any]:
    """Calculate weighted GPA (both 10-scale and 4-scale) and failed credits."""
    parsed = [c if isinstance(c, CourseGrade) else CourseGrade(**c) for c in courses]
    if not parsed:
        raise ValueError("courses list must not be empty")

    total_credits = sum(c.credits for c in parsed)
    weighted_10 = sum(c.credits * c.score_10 for c in parsed)
    weighted_4 = 0.0
    failed_credits = 0.0

    for c in parsed:
        conv = convert_10_to_4(c.score_10)
        weighted_4 += c.credits * conv["score_4"]
        if not conv["passed"]:
            failed_credits += c.credits

    gpa_10 = round(weighted_10 / total_credits, 2)
    gpa_4 = round(weighted_4 / total_credits, 2)
    debt_ratio = round(failed_credits / total_credits, 4)

    return {
        "total_credits": total_credits,
        "failed_credits": failed_credits,
        "debt_ratio": debt_ratio,
        "debt_percent": round(debt_ratio * 100, 2),
        "gpa_10": gpa_10,
        "gpa_4": gpa_4,
        "rank": convert_4_to_10_approx(gpa_4)["rank"],
    }


def calculate_credit_debt_ratio(failed_credits: float, total_registered_or_program_credits: float) -> dict[str, Any]:
    """Compute credit debt ratio (tỷ lệ tín chỉ nợ)."""
    if total_registered_or_program_credits <= 0:
        raise ValueError("total_registered_or_program_credits must be > 0")
    ratio = failed_credits / total_registered_or_program_credits
    return {
        "failed_credits": failed_credits,
        "total_credits": total_registered_or_program_credits,
        "debt_ratio": round(ratio, 4),
        "debt_percent": round(ratio * 100, 2),
        "exceeds_50_percent": ratio > 0.50,
    }


def classify_drl(drl_score: float) -> dict[str, Any]:
    """Classify training score (Điểm rèn luyện — ĐRL) per MOET/ICTU framework."""
    if not (0.0 <= drl_score <= 100.0):
        raise ValueError("drl_score must be between 0 and 100")
    if drl_score >= 90:
        rank = "Xuất sắc"
    elif drl_score >= 80:
        rank = "Tốt"
    elif drl_score >= 65:
        rank = "Khá"
    elif drl_score >= 50:
        rank = "Trung bình"
    elif drl_score >= 35:
        rank = "Yếu"
    else:
        rank = "Kém"
    return {"drl_score": drl_score, "drl_rank": rank}


def evaluate_academic_warning_ictu(
    semester_gpa_4: float | None = None,
    cumulative_gpa_4: float | None = None,
    study_year: int = 1,
    semester_failed_credits: float = 0.0,
    semester_registered_credits: float | None = None,
    cumulative_failed_credits: float = 0.0,
    is_first_semester: bool = False,
) -> dict[str, Any]:
    """Evaluate ICTU / MOET Circular 08 academic warning thresholds."""
    triggered_reasons: list[str] = []

    # 1. Failed credits in semester (> 50% registered credits)
    if semester_registered_credits and semester_registered_credits > 0:
        debt = semester_failed_credits / semester_registered_credits
        if debt > 0.50:
            triggered_reasons.append(
                f"Tổng số tín chỉ không đạt trong học kỳ vượt quá 50% khối lượng đăng ký "
                f"({semester_failed_credits}/{semester_registered_credits} = {debt * 100:.1f}%)."
            )

    # 2. Cumulative failed credits (> 24 credits)
    if cumulative_failed_credits > 24:
        triggered_reasons.append(
            f"Tổng số tín chỉ nợ đọng từ đầu khóa vượt quá 24 tín chỉ ({cumulative_failed_credits} TC)."
        )

    # 3. Semester GPA threshold (< 0.80 first semester, < 1.00 subsequent semesters)
    if semester_gpa_4 is not None:
        sem_threshold = 0.80 if is_first_semester else 1.00
        if semester_gpa_4 < sem_threshold:
            triggered_reasons.append(
                f"Điểm trung bình học kỳ ({semester_gpa_4:.2f}) thấp hơn ngưỡng {sem_threshold:.2f}."
            )

    # 4. Cumulative CPA threshold by study year (Y1 < 1.2, Y2 < 1.4, Y3 < 1.6, Y4+ < 1.8)
    if cumulative_gpa_4 is not None:
        cpa_thresholds = {1: 1.20, 2: 1.40, 3: 1.60}
        cpa_threshold = cpa_thresholds.get(study_year, 1.80)
        if cumulative_gpa_4 < cpa_threshold:
            triggered_reasons.append(
                f"Điểm trung bình tích lũy năm {study_year} ({cumulative_gpa_4:.2f}) "
                f"thấp hơn ngưỡng {cpa_threshold:.2f}."
            )

    return {
        "is_warned": len(triggered_reasons) > 0,
        "triggered_reasons": triggered_reasons,
    }


def evaluate_scholarship_eligibility(
    semester_gpa_4: float,
    drl_score: float,
    registered_credits: float = 15.0,
    min_credits_required: float = 15.0,
    has_failed_course: bool = False,
    has_disciplinary_action: bool = False,
) -> dict[str, Any]:
    """Evaluate HBKKHT (Học bổng khuyến khích học tập) eligibility & tier."""
    drl_info = classify_drl(drl_score)
    blockers: list[str] = []

    if registered_credits < min_credits_required:
        blockers.append(f"Số tín chỉ đăng ký ({registered_credits}) thấp hơn mức tối thiểu ({min_credits_required} TC).")
    if has_failed_course:
        blockers.append("Có học phần không đạt (điểm F) trong học kỳ xét học bổng.")
    if has_disciplinary_action:
        blockers.append("Bị xử lý kỷ luật từ mức khiển trách trở lên.")
    if semester_gpa_4 < 2.50:
        blockers.append(f"Điểm trung bình học kỳ ({semester_gpa_4:.2f}) < 2.50 (chưa đạt loại Khá).")
    if drl_score < 65:
        blockers.append(f"Điểm rèn luyện ({drl_score}) < 65 (chưa đạt loại Khá).")

    if blockers:
        return {
            "eligible": False,
            "tier": None,
            "drl_rank": drl_info["drl_rank"],
            "blockers": blockers,
        }

    if semester_gpa_4 >= 3.60 and drl_score >= 90:
        tier = "Xuất sắc"
    elif semester_gpa_4 >= 3.20 and drl_score >= 80:
        tier = "Giỏi"
    else:
        tier = "Khá"

    return {
        "eligible": True,
        "tier": tier,
        "drl_rank": drl_info["drl_rank"],
        "blockers": [],
    }
