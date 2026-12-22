param(
    [string]$Python = "python",
    [string]$Solver = "../aacbo-solver",
    [string]$OutputDir = "../aacbo-v12-result"
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    & $Python -B -m confirm12.start plan
    if ($LASTEXITCODE -ne 0) { throw "Plan verification failed" }
    & $Python -B -m unittest -v confirm12.test_run
    if ($LASTEXITCODE -ne 0) { throw "Replay test failed" }
    & $Python -B -u -m confirm12.start run --solver $Solver --out $OutputDir --workers 12
    if ($LASTEXITCODE -ne 0) { throw "Experiment incomplete, preserve output and inspect logs" }
} finally {
    Pop-Location
}
