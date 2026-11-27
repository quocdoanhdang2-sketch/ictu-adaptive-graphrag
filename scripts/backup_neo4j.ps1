<#
.SYNOPSIS
    Backup Neo4j 5.x ICTU Knowledge Graph into backups/ictu_kg.dump.
.DESCRIPTION
    Safely stops the ictu-neo4j container, runs `neo4j-admin database dump neo4j`
    via an ephemeral neo4j:5.26-community container mounting ./neo4j_data and ./backups,
    saves backups/ictu_kg.dump, restarts Neo4j, and waits until container is healthy.
#>
param(
    [string]$OutputName = "ictu_kg.dump"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$BackupDir = Join-Path $ProjectRoot "backups"
$DataDir = Join-Path $ProjectRoot "neo4j_data"

New-Item -ItemType Directory -Force -Path $BackupDir | Out-Null

Write-Host "[1/4] Stopping ictu-neo4j container for consistent offline dump..." -ForegroundColor Cyan
Push-Location $ProjectRoot
try {
    docker compose stop neo4j | Out-Null

    Write-Host "[2/4] Running neo4j-admin database dump neo4j -> /backups..." -ForegroundColor Cyan
    docker run --rm `
        -v "${DataDir}:/data" `
        -v "${BackupDir}:/backups" `
        neo4j:5.26-community `
        neo4j-admin database dump neo4j --to-path=/backups --overwrite-destination=true

    $RawDump = Join-Path $BackupDir "neo4j.dump"
    $TargetDump = Join-Path $BackupDir $OutputName
    if (-not (Test-Path $RawDump)) {
        throw "Expected dump file not found at $RawDump"
    }
    Move-Item -Force -Path $RawDump -Destination $TargetDump
    $SizeKB = [math]::Round((Get-Item $TargetDump).Length / 1KB, 1)
    Write-Host "  -> Saved backup: $TargetDump ($SizeKB KB)" -ForegroundColor Green

    Write-Host "[3/4] Restarting ictu-neo4j container..." -ForegroundColor Cyan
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
    Write-Host "SUCCESS: Neo4j is healthy and backup is ready at backups/$OutputName" -ForegroundColor Green
}
finally {
    Pop-Location
}
