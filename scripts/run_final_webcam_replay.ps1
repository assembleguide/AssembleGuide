param(
    [switch]$Run,
    [ValidateSet("settle", "v4")]
    [string]$HandVersion = "settle"
)

$ErrorActionPreference = "Stop"
$oldPythonPath = $env:PYTHONPATH

Push-Location (Split-Path $PSScriptRoot -Parent)

try {
    $env:PYTHONPATH = "$PWD\src"
    $data = "C:\AssembleGuide_data"
    $incoming = "$HOME\Desktop\AssembleGuide_final_assets"

    $required = @(
        "runs/heads/resnet18_webmix_r3_s0_261210_0426.pt",
        "data/registry/base6_resnet18_webcam.npz",
        "data/d1_fixed/meta.csv",
        "configs/calibration/webcam.yaml",
        "$data/models/hand_landmarker.task"
    )

    foreach ($design in @("D01", "D02")) {
        $required += "$data/raw/webcam/${design}_P1_01W_TOP.mp4"
        $required += "$data/raw/webcam/${design}_P1_01W_SIDE.mp4"
    }

    if (-not $Run) {
        Write-Host "DRY RUN: no inference"
        Write-Host "Hand version: $HandVersion"
        foreach ($path in $required) {
            if (Test-Path $path) {
                Write-Host "OK: $path"
            }
            else {
                Write-Host "MISSING: $path"
            }
        }
        return
    }

    foreach ($path in $required) {
        if (-not (Test-Path $path -PathType Leaf)) {
            throw "Missing required file: $path"
        }
    }

    $head = $required[0]
    $hash = (Get-FileHash $head -Algorithm MD5).Hash

    if ($hash -ne "f018705082629356962962cc8fd471bd") {
        throw "Webcam head MD5 mismatch"
    }

    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $output = "runs/final_validation/${stamp}_${HandVersion}"

    New-Item -ItemType Directory -Path $output |
        Out-Null

    git rev-parse HEAD |
        Set-Content "$output/commit.txt"

    git status --porcelain |
        Set-Content "$output/git_status.txt"

    Get-FileHash $required[0], $required[1] -Algorithm SHA256 |
        Export-Csv "$output/asset_hashes.csv" -NoTypeInformation

    foreach ($design in @("D01", "D02")) {
        Write-Host "`n=== FINAL REPLAY: $design ==="

        python -m assembleguide.app `
            --device webcam `
            --hand-version $HandVersion `
            --design $design `
            --top "$data/raw/webcam/${design}_P1_01W_TOP.mp4" `
            --side "$data/raw/webcam/${design}_P1_01W_SIDE.mp4" `
            --model "$data/models/hand_landmarker.task" `
            --side-offset 0 `
            --max-skew-ms 40 `
            --plate-surface-z-mm 0 `
            --confirm-empty-start `
            --output "$output/$design"

        if ($LASTEXITCODE -ne 0) {
            throw "Replay failed: $design"
        }

        if (-not (Test-Path "$output/$design/realtime_summary.json")) {
            throw "Missing replay summary: $design"
        }

        $summary = Get-Content `
            "$output/$design/realtime_summary.json" `
            -Raw -Encoding UTF8 | ConvertFrom-Json

        if ($summary.PSObject.Properties.Name -notcontains "error") {
            throw "Missing runtime error field: $design"
        }

        if ($summary.error) {
            throw "Runtime error in $design : $($summary.error)"
        }

        if ($summary.requests -lt 1) {
            throw "No judgment requests: $design"
        }

        Write-Host "Runtime summary check PASS: $design"
    }

    python scripts/summarize_assembly_runs.py `
        --root $output `
        --output "$output/comparison.csv"

    if ($LASTEXITCODE -ne 0) {
        throw "Summary failed"
    }

    Import-Csv "$output/comparison.csv" |
        Format-List

    Write-Host "FINAL REPLAY EXECUTION COMPLETE"
    Write-Host "Results: $output"
    Write-Host "Independent accuracy: NOT EVALUATED"
}
finally {
    Pop-Location
    $env:PYTHONPATH = $oldPythonPath
}
