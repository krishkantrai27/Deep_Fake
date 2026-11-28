# DeepTrace AI — Full Automated Pipeline Runner (Phase 10)
# PowerShell execution script for complete reproducible verification.

param (
    [switch]$SkipTests = $false,
    [switch]$SkipEval = $false,
    [switch]$SkipBuild = $false,
    [string]$Device = "cpu"
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path "$ScriptDir\.."
Set-Location $ProjectRoot

Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host " DeepTrace AI — Full Automated Reproduction Pipeline (Phase 10)" -ForegroundColor Cyan
Write-Host " Working Directory: $ProjectRoot" -ForegroundColor Cyan
Write-Host "=====================================================================" -ForegroundColor Cyan

# 1. Check Python virtual environment
$PythonBin = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }
Write-Host "`n[1/5] Checking Python interpreter..." -ForegroundColor Yellow
& $PythonBin --version
if ($LASTEXITCODE -ne 0) {
    Write-Error "Python executable failed to run."
}

# 2. Check and prepare dataset splits if missing
Write-Host "`n[2/5] Verifying dataset splits..." -ForegroundColor Yellow
if (-not (Test-Path "splits\train.csv")) {
    Write-Host "Splits not found; generating identity-disjoint splits..." -ForegroundColor DarkYellow
    & $PythonBin -m training.dataset_loader --subset 200
} else {
    Write-Host "Existing identity-disjoint splits verified in splits/." -ForegroundColor Green
}

# 3. Run backend unit & contract tests
if (-not $SkipTests) {
    Write-Host "`n[3/5] Running full test suite (pytest)..." -ForegroundColor Yellow
    & $PythonBin -m pytest -q
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Test suite failed."
    }
    Write-Host "Full test suite passed successfully!" -ForegroundColor Green
} else {
    Write-Host "`n[3/5] Skipping tests as requested." -ForegroundColor DarkGray
}

# 4. Run cross-dataset evaluation benchmark
if (-not $SkipEval) {
    Write-Host "`n[4/5] Executing cross-dataset generalization benchmark..." -ForegroundColor Yellow
    & $PythonBin -m training.eval_cross --device $Device
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Cross-dataset evaluation failed."
    }
    Write-Host "Cross-dataset evaluation completed. Results written to results/." -ForegroundColor Green
} else {
    Write-Host "`n[4/5] Skipping evaluation as requested." -ForegroundColor DarkGray
}

# 5. Build frontend
if (-not $SkipBuild) {
    Write-Host "`n[5/5] Building React dashboard frontend..." -ForegroundColor Yellow
    if (Get-Command npm -ErrorAction SilentlyContinue) {
        npm run build
        if ($LASTEXITCODE -ne 0) {
            Write-Error "Frontend build failed."
        }
        Write-Host "Frontend build completed successfully." -ForegroundColor Green
    } else {
        Write-Host "npm not found in PATH; skipping frontend build." -ForegroundColor DarkYellow
    }
} else {
    Write-Host "`n[5/5] Skipping frontend build as requested." -ForegroundColor DarkGray
}

Write-Host "`n=====================================================================" -ForegroundColor Cyan
Write-Host " DeepTrace AI Pipeline Execution Finished Successfully!" -ForegroundColor Green
Write-Host "=====================================================================" -ForegroundColor Cyan
