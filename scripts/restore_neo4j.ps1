<#
.SYNOPSIS
    Restore Neo4j 5.x ICTU Knowledge Graph from backups/ictu_kg.dump (< 1 minute).
.DESCRIPTION
    Loads backups/ictu_kg.dump into ./neo4j_data using `neo4j-admin database load neo4j`,
    restarts ictu-neo4j, and verifies healthy status without re-running LLM ingestion APIs.
#>
param(
    [string]$DumpFile = "backups/ictu_kg.dump"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$BackupDir = Join-Path $ProjectRoot "backups"
$DataDir = Join-Path $ProjectRoot "neo4j_data"
$ResolvedDump = if ([System.IO.Path]::IsPathRooted($DumpFile)) { $DumpFile } else { Join-Path $ProjectRoot $DumpFile }

if (-not (Test-Path $ResolvedDump)) {
    throw "Dump file not found: $ResolvedDump"
}

New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
New-Item -ItemType Directory -Force -Path $BackupDir | Out-Null

Write-Host "[1/4] Stopping ictu-neo4j container..." -ForegroundColor Cyan
Push-Location $ProjectRoot
try {
    docker compose stop neo4j 2>$null | Out-Null

    # neo4j-admin database load expects <dbname>.dump inside --from-path
    $TempNamedDump = Join-Path $BackupDir "neo4j.dump"
    Copy-Item -Force -Path $ResolvedDump -Destination $TempNamedDump

    Write-Host "[2/4] Loading $DumpFile into Neo4j database..." -ForegroundColor Cyan
    try {
        docker run --rm `
            -v "${DataDir}:/data" `
            -v "${BackupDir}:/backups" `
            neo4j:5.26-community `
            neo4j-admin database load neo4j --from-path=/backups --overwrite-destination=true
    }
    finally {
        Remove-Item -Force -ErrorAction SilentlyContinue $TempNamedDump
    }

    Write-Host "[3/4] Starting ictu-neo4j container..." -ForegroundColor Cyan
    docker compose up -d neo4j | Out-Null

    Write-Host "[4/4] Waiting for ictu-neo4j healthcheck..." -ForegroundColor Cyan
    $Healthy = $false
    for ($i = 0; $i -lt 36; $i++) {
        $Status = docker inspect --format "{{.State.Health.Status}}" ictu-neo4j 2>$null
        if ($Status -eq "healthy") {
            $Healthy = $true
            break
        }
        Start-Sleep -Seconds 5
    }
    if (-not $Healthy) {
        throw "ictu-neo4j did not become healthy in time (last status: $Status)."
    }
    Write-Host "SUCCESS: Restored ICTU Knowledge Graph from $DumpFile and Neo4j is healthy!" -ForegroundColor Green
}
finally {
    Pop-Location
}
