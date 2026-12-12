"""SIS Credit Audit Skill (Phase 2 Runtime Skill).

Deterministic graduation progress & credit audit for ICTU students across standard
programs (default ICTU training framework benchmarks: 130 credits for Cử nhân/đại trà
and 150 credits for Kỹ sư, customizable via ``required_credits``), CPA thresholds,
and exit standards under ``QĐ 580/QĐ-ĐHCNTT&TT`` and ``QĐ 1117/QĐ-ĐHCNTT&TT``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

DEFAULT_REGULATION_REFS: tuple[str, ...] = (
    "QĐ 580/QĐ-ĐHCNTT&TT",
    "QĐ 1117/QĐ-ĐHCNTT&TT",
)

DEFAULT_BENCHMARK_NOTE = (
    "Mốc tổng số tín chỉ mặc định (130 tín chỉ hệ đại trà/cử nhân, 150 tín chỉ hệ kỹ sư) "
    "là khung chương trình đào tạo tham chiếu của ICTU và có thể tùy chỉnh qua tham số required_credits."
)


@dataclass(frozen=True)
class CreditAuditResult:
    program_type: str
    required_credits: int
    completed_credits: int
    remaining_credits: int
    progress_pct: float
    cpa_4: float
    english_exit_met: bool
    defense_eligible: bool
    graduation_eligible: bool
    warnings: list[str]
    recommendations: list[str]
    regulation_refs: list[str] = field(default_factory=lambda: list(DEFAULT_REGULATION_REFS))
    benchmark_note: str = DEFAULT_BENCHMARK_NOTE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def format_credit_audit_summary(result: CreditAuditResult) -> str:
    """Format a deterministic Vietnamese audit note suitable for LLM grounding."""
    defense_str = "ĐỦ ĐIỀU KIỆN làm/bảo vệ ĐATN-KLTN" if result.defense_eligible else "CHƯA ĐỦ ĐIỀU KIỆN làm/bảo vệ ĐATN-KLTN"
    grad_str = "ĐỦ ĐIỀU KIỆN xét tốt nghiệp" if result.graduation_eligible else "CHƯA ĐỦ ĐIỀU KIỆN xét tốt nghiệp"
    refs = ", ".join(result.regulation_refs)
    parts = [
        (
            f"Kiểm toán tín chỉ tốt nghiệp ICTU ({refs}): "
            f"Đã tích lũy {result.completed_credits}/{result.required_credits} tín chỉ "
            f"({result.progress_pct}%, còn thiếu {result.remaining_credits} TC), CPA = {result.cpa_4:.2f}/4.00. "
            f"Kết luận: {defense_str}; {grad_str}."
        ),
        result.benchmark_note,
    ]
    if result.warnings:
        parts.append("Cảnh báo: " + "; ".join(result.warnings))
    if result.recommendations:
        parts.append("Khuyến nghị: " + "; ".join(result.recommendations))
    return " ".join(parts)


def audit_graduation_credits(
    completed_credits: int,
    cpa_4: float,
    program_type: str = "dai_tra",
    required_credits: int | None = None,
    english_exit_met: bool = False,
    failed_credits: int = 0,
) -> CreditAuditResult:
    """Audit graduation readiness deterministically against ICTU credit & CPA rules.

    Note: Program credit totals (130 for standard/bachelor, 150 for engineering) are default
    ICTU training framework benchmarks and can be customized via ``required_credits``.
    """
    norm_prog = (program_type or "dai_tra").strip().lower()
    req_cr = required_credits if required_credits is not None else (150 if "ky_su" in norm_prog else 130)
    comp = max(0, int(completed_credits))
    rem = max(0, req_cr - comp)
    pct = round(min(100.0, (comp / max(req_cr, 1)) * 100.0), 1)
    cpa = max(0.0, min(4.0, float(cpa_4)))

    warnings: list[str] = []
    recs: list[str] = []

    if cpa < 2.0:
        warnings.append(f"CPA tích lũy ({cpa:.2f}) dưới ngưỡng tốt nghiệp tối thiểu 2.00 (QĐ 580/QĐ-ĐHCNTT&TT).")
        recs.append("Đăng ký học cải thiện các học phần điểm D/D+ để nâng CPA >= 2.00.")
    if failed_credits > 0:
        warnings.append(f"Còn {failed_credits} tín chỉ điểm F chưa trả nợ.")
        recs.append("Ưu tiên đăng ký học lại các học phần điểm F trước học kỳ cuối.")
    if not english_exit_met:
        warnings.append("Chưa hoàn thành chuẩn đầu ra Ngoại ngữ theo quy định ICTU (QĐ 1117/QĐ-ĐHCNTT&TT).")
        recs.append("Nộp chứng chỉ ngoại ngữ đạt chuẩn (tương đương bậc 3/6 KNLNN) trước đợt xét tốt nghiệp.")
    if rem > 0:
        recs.append(f"Cần tích lũy thêm {rem} tín chỉ để hoàn thành đủ {req_cr} tín chỉ chương trình.")

    defense_eligible = (rem <= 15) and (cpa >= 2.0) and (failed_credits <= 6)
    graduation_eligible = (rem == 0) and (cpa >= 2.0) and (failed_credits == 0) and english_exit_met

    benchmark_note = (
        f"Tổng số tín chỉ yêu cầu được tùy chỉnh theo tham số required_credits = {req_cr} TC."
        if required_credits is not None
        else DEFAULT_BENCHMARK_NOTE
    )

    return CreditAuditResult(
        program_type=norm_prog,
        required_credits=req_cr,
        completed_credits=comp,
        remaining_credits=rem,
        progress_pct=pct,
        cpa_4=round(cpa, 2),
        english_exit_met=english_exit_met,
        defense_eligible=defense_eligible,
        graduation_eligible=graduation_eligible,
        warnings=warnings,
        recommendations=recs,
        regulation_refs=list(DEFAULT_REGULATION_REFS),
        benchmark_note=benchmark_note,
    )
