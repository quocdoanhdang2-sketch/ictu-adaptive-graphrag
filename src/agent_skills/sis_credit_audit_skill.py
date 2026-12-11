"""SIS Credit Audit Skill (Phase 2 Runtime Skill).

Deterministic graduation progress & credit audit for ICTU students across standard
programs (120–150 credits depending on degree type), GPA thresholds, and exit standards.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_graduation_credits(
    completed_credits: int,
    cpa_4: float,
    program_type: str = "dai_tra",
    required_credits: int | None = None,
    english_exit_met: bool = False,
    failed_credits: int = 0,
) -> CreditAuditResult:
    """Audit graduation readiness deterministically against ICTU credit & CPA rules."""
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
        warnings.append("Chưa hoàn thành chuẩn đầu ra Ngoại ngữ theo quy định ICTU.")
        recs.append("Nộp chứng chỉ ngoại ngữ đạt chuẩn (tương đương bậc 3/6 KNLNN) trước đợt xét tốt nghiệp.")
    if rem > 0:
        recs.append(f"Cần tích lũy thêm {rem} tín chỉ để hoàn thành đủ {req_cr} tín chỉ chương trình.")

    defense_eligible = (rem <= 15) and (cpa >= 2.0) and (failed_credits <= 6)
    graduation_eligible = (rem == 0) and (cpa >= 2.0) and (failed_credits == 0) and english_exit_met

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
    )
