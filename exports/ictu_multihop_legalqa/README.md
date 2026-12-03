---
language:
- vi
license: mit
pretty_name: ICTU-MultiHop-LegalQA
size_categories:
- n<1K
task_categories:
- question-answering
tags:
- vietnamese
- legal-qa
- graphrag
- multi-hop
- university-regulations
- ictu
---

# ICTU-MultiHop-LegalQA

**ICTU-MultiHop-LegalQA** is an open Vietnamese multi-hop legal question-answering benchmark built from official academic and student-affairs regulations of the **University of Information and Communication Technology (ICTU — Thai Nguyen University)**.

All records are automatically scrubbed for Personally Identifiable Information (student IDs, email addresses, and phone numbers) before export.

## Dataset Summary

- **Total examples:** `180`
- **Splits (stratified by `category`):**
  - `train`: `125` (`train.jsonl`)
  - `validation`: `25` (`validation.jsonl`)
  - `test`: `30` (`test.jsonl`)
- **PII redactions performed:** `1`
- **Generated at (UTC):** `2026-12-03T05:47:28.032986+00:00`

### Category Distribution

| Category | Count |
|---|---:|
| `cross_reference` | 36 |
| `exception_temporal` | 36 |
| `multi_condition_calc` | 36 |
| `multi_turn_context` | 36 |
| `simple_lookup` | 36 |

## Schema

Each line in `train.jsonl`, `validation.jsonl`, and `test.jsonl` is a JSON object with:
- `id` (`string`): Unique question identifier.
- `category` (`string`): Reasoning type (`simple_lookup`, `cross_reference`, `multi_condition_calc`, `exception_temporal`, `multi_turn_context`).
- `expected_strategy` (`string`): Target adaptive routing strategy (`DIRECT_LLM`, `HYBRID_SEARCH`, `GRAPH_TRAVERSAL`, `DEEP_HYPOTHESIS`).
- `user_profile` (`object`): Optional student context (`program_type`, `cohort`, `student_year`).
- `chat_history` (`list[object]`): Optional prior conversation turns for multi-turn disambiguation.
- `question` (`string`): User query in Vietnamese.
- `ground_truth` (`string`): Verified reference answer grounded in official regulations.
- `source_node_ids` (`list[string]`): Canonical clause IDs (`doc_id_D<dieu>_K<khoan>`).
- `expected_citations` (`list[string]`): Human-readable regulation citations.

## Inter-Annotator Agreement

- **Cohen's Kappa:** `N/A`
- **Source Metadata:** `{"annotators": ["Dang Quoc Doanh (@quocdoanhdang2-sketch)", "Ngo Quang Minh (@[REDACTED_STUDENT_ID]-arch)"], "total_reviewed": 180, "consensus_gold_count": 175, "disagreement_count": 5, "strategy_kappa": 0.9531, "approval_agreement_rate": 1.0, "strategy_agreement": {"cohen_kappa": 0.9531, "interpretation": "Almost perfect agreement", "raw_agreement_rate": 0.9722}, "ground_truth_approval": {"cohen_kappa": 1.0, "interpretation": "Almost perfect agreement", "raw_agreement_rate": 1.0, "approval_agreement_rate": 1.0, "note": "single_class_perfect_agreement"}, "approval_note": "single_class_perfect_agreement"}`

## Authors & License

Developed by **Dang Quoc Doanh** (`@quocdoanhdang2-sketch`) and **Ngo Quang Minh** (`@dtc245160017-arch`), Computer Science K23A, University of Information and Communication Technology (ICTU), Thai Nguyen University.

Released under the **MIT License**.

## Citation

```bibtex
@dataset{dang2026ictumultihoplegalqa,
  title     = {ICTU-MultiHop-LegalQA: A Vietnamese Multi-Hop Regulation Question-Answering Benchmark},
  author    = {Dang, Quoc Doanh and Ngo, Quang Minh},
  year      = {2026},
  publisher = {University of Information and Communication Technology (ICTU), Thai Nguyen University},
  license   = {MIT},
  url       = {https://github.com/quocdoanhdang2-sketch/ictu-adaptive-graphrag}
}
```
