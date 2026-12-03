"""Continuous Incremental Ingestion + Agent Harness Regression Gate (Axis 2).

Detects added/modified/removed files in ``data/raw/`` via SHA-256 against
``data/raw/sync_manifest.json`` so only changed documents are re-processed.
Before committing the updated manifest, runs the 6-invariant ``agent_harness``
as a Regression Gate; if any invariant fails, the manifest is rolled back and
an error report is written to ``results/sync_gate_report.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.harness.agent_harness import run_harness

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_MANIFEST_PATH = Path("data/raw/sync_manifest.json")
DEFAULT_GATE_REPORT_PATH = Path("results/sync_gate_report.json")

RAW_DOC_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".doc", ".md"})


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming 64 KB chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            block = fh.read(65536)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        return {"updated_at": None, "files": {}}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def save_manifest(manifest_path: Path, files_map: dict[str, dict[str, Any]]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now(UTC).isoformat(),
        "total_files": len(files_map),
        "files": files_map,
    }
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def detect_raw_delta(
    raw_dir: Path = DEFAULT_RAW_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> dict[str, Any]:
    """Compare current files in ``raw_dir`` against ``sync_manifest.json`` by SHA-256."""
    old_manifest = load_manifest(manifest_path)
    old_files: dict[str, dict[str, Any]] = dict(old_manifest.get("files") or {})

    current_files: dict[str, dict[str, Any]] = {}
    if raw_dir.exists():
        for path in sorted(raw_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in RAW_DOC_EXTENSIONS:
                current_files[path.name] = {
                    "sha256": compute_file_sha256(path),
                    "size_bytes": path.stat().st_size,
                    "path": path.as_posix(),
                }

    added: list[str] = []
    modified: list[str] = []
    unchanged: list[str] = []
    removed: list[str] = [name for name in old_files if name not in current_files]

    for name, meta in current_files.items():
        if name not in old_files:
            added.append(name)
        elif old_files[name].get("sha256") != meta["sha256"]:
            modified.append(name)
        else:
            unchanged.append(name)

    return {
        "added": added,
        "modified": modified,
        "removed": removed,
        "unchanged": unchanged,
        "has_changes": bool(added or modified or removed),
        "current_files": current_files,
        "previous_files": old_files,
    }


def run_incremental_sync(
    raw_dir: Path = DEFAULT_RAW_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    gate_report_path: Path = DEFAULT_GATE_REPORT_PATH,
    dry_run: bool = False,
    harness_fn: Callable[..., dict[str, Any]] = run_harness,
    on_delta_fn: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute SHA-256 delta sync guarded by the 6-invariant Agent Harness Regression Gate."""
    delta = detect_raw_delta(raw_dir=raw_dir, manifest_path=manifest_path)
    previous_manifest_raw = manifest_path.read_text(encoding="utf-8") if manifest_path.exists() else None

    if delta["has_changes"] and not dry_run and on_delta_fn is not None:
        on_delta_fn(delta)

    # Run Regression Gate (6 invariants) before committing manifest
    gate_result = harness_fn(live=False)
    gate_passed = bool(gate_result.get("all_passed", False))

    status = "no_changes"
    rolled_back = False

    if not gate_passed:
        rolled_back = True
        status = "rolled_back"
        # Restore previous manifest state if it existed
        if previous_manifest_raw is not None:
            manifest_path.write_text(previous_manifest_raw, encoding="utf-8")
        elif manifest_path.exists():
            manifest_path.unlink()
    elif dry_run:
        status = "dry_run_passed"
    else:
        if delta["has_changes"] or not manifest_path.exists():
            save_manifest(manifest_path, delta["current_files"])
            status = "committed"
        else:
            status = "up_to_date"

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dry_run": dry_run,
        "status": status,
        "rolled_back": rolled_back,
        "delta": {
            "added": delta["added"],
            "modified": delta["modified"],
            "removed": delta["removed"],
            "unchanged_count": len(delta["unchanged"]),
            "has_changes": delta["has_changes"],
        },
        "regression_gate": {
            "all_passed": gate_passed,
            "passed": gate_result.get("passed", 0),
            "total": gate_result.get("total", 6),
        },
        "manifest_path": manifest_path.as_posix(),
    }

    gate_report_path.parent.mkdir(parents=True, exist_ok=True)
    gate_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Incremental SHA-256 delta sync with Regression Gate.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_GATE_REPORT_PATH)
    parser.add_argument("--dry-run", action="store_true", help="Detect delta and run gate without mutating manifest.")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    report = run_incremental_sync(
        raw_dir=args.raw_dir,
        manifest_path=args.manifest,
        gate_report_path=args.report,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["regression_gate"]["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
