$ErrorActionPreference = "Stop"

$Project = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
$Experiment = Join-Path $Project "experiments\2026-11-02_nested_stacking"
$Python = "C:\Users\GEM07\AppData\Local\Programs\Python\Python313\python.exe"
$RunNested = Join-Path $Experiment "scripts\run_nested.py"
$Evaluate = Join-Path $Experiment "scripts\evaluate.py"
$Summarize = Join-Path $Experiment "scripts\summarize.py"
$Runs = Join-Path $Experiment "runs"
$LogDir = Join-Path $Experiment "logs"
$Seeds = @(42, 2026, 777)
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogPath = Join-Path $LogDir ("resume_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log")

function Get-RemainingCount([int]$OuterFold) {
    $Remaining = 0
    foreach ($Seed in $Seeds) {
        if ($Seed -eq 42) {
            $Variants = @("xgb", "lgb", "ebm_native")
        } else {
            $Variants = @("xgb", "lgb", "ebm_bag0", "ebm_bag1", "ebm_bag2", "ebm_bag3")
        }
        foreach ($InnerFold in 0..3) {
            foreach ($Variant in $Variants) {
                $Stem = Join-Path $Runs ("outer{0}_repeat{1}_inner{2}_{3}" -f $OuterFold, $Seed, $InnerFold, $Variant)
                if (-not ((Test-Path ($Stem + ".npz")) -and (Test-Path ($Stem + ".json")))) {
                    $Remaining += 1
                }
            }
        }
    }
    return $Remaining
}

Set-Location $Project
Start-Transcript -Path $LogPath | Out-Null
try {
    Write-Host "Project: $Project"
    Write-Host "Python: $Python"
    Write-Host "No per-model time limit is imposed by this terminal runner."
    foreach ($OuterFold in 2..4) {
        $Remaining = Get-RemainingCount $OuterFold
        Write-Host "OUTER_FOLD=$OuterFold REMAINING=$Remaining"
        while ($Remaining -gt 0) {
            & $Python $RunNested --outer-fold $OuterFold --max-models 1
            if ($LASTEXITCODE -ne 0) {
                throw "Training failed with exit code $LASTEXITCODE; rerun this script to resume from saved models."
            }
            $Remaining = Get-RemainingCount $OuterFold
            Write-Host "OUTER_FOLD=$OuterFold REMAINING=$Remaining"
        }
        & $Python $Evaluate --outer-fold $OuterFold
        if ($LASTEXITCODE -ne 0) {
            throw "Evaluation failed for outer fold $OuterFold"
        }
        & $Python $Summarize
        if ($LASTEXITCODE -ne 0) {
            throw "Summary failed for outer fold $OuterFold"
        }
    }
    Write-Host "All five outer folds are complete. See results\summary.json. No submission was generated or modified."
} finally {
    Stop-Transcript | Out-Null
}
