param(
    [ValidateSet("pilot","full")][string]$Stage = "pilot",
    [string]$Python = "python",
    [string]$Solver = "../aacbo-solver",
    [string]$OutputDir = "../aacbo-v13-result"
)
$ErrorActionPreference = "Stop"
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    & $Python -B setup_v13.py
    if ($LASTEXITCODE -ne 0) { throw "AACBO dependency check failed" }
    & $Python -B -m v13.machine plan --stage $Stage
    if ($LASTEXITCODE -ne 0) { throw "Plan verification failed" }
    & $Python -B -m unittest -v v13.test_machine
    if ($LASTEXITCODE -ne 0) { throw "Offline preflight failed" }
    & $Python -B -u -m v13.machine run --stage $Stage --workers 12 --solver $Solver --out $OutputDir
    if ($LASTEXITCODE -ne 0) { throw "Incomplete experiment. Preserve the results for resume." }
} finally { Pop-Location }
