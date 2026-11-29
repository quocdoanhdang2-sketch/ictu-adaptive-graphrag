$ErrorActionPreference = "Stop"

# Ensure uv is discoverable on Windows
if (Test-Path "$env:USERPROFILE\.local\bin") {
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " ICTU Adaptive GraphRAG - Full 4-Gate Quality Verification" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

Write-Host "`n[Gate 1/4] Ruff Lint Check (src/ & tests/)..." -ForegroundColor Yellow
uv run ruff check src/ tests/
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n[Gate 2/4] Mypy Static Type Check (src/)..." -ForegroundColor Yellow
uv run mypy src/
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n[Gate 3/4] Bandit Security Scan (src/, -ll)..." -ForegroundColor Yellow
uv run bandit -r src/ -ll
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n[Gate 4/4] Pytest Unit & Adversarial Suite + Agent Harness..." -ForegroundColor Yellow
uv run pytest -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

uv run python -m src.harness.agent_harness
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nALL 4 QUALITY GATES PASSED 100%!" -ForegroundColor Green
