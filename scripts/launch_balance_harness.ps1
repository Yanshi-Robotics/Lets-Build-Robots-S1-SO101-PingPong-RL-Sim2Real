# Windows PowerShell launcher for the SO-101 5V RL Ping-Pong Balance Test Harness
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)

$PythonExe = $null
if ($env:HARNESS_PYTHON -and (Test-Path $env:HARNESS_PYTHON)) {
  $PythonExe = $env:HARNESS_PYTHON
} elseif ($env:VIRTUAL_ENV -and (Test-Path (Join-Path $env:VIRTUAL_ENV "Scripts\python.exe"))) {
  $PythonExe = Join-Path $env:VIRTUAL_ENV "Scripts\python.exe"
} elseif (Test-Path (Join-Path $RepoRoot ".venv\Scripts\python.exe")) {
  $PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
} else {
  $PythonExe = "python"
}

Push-Location $RepoRoot
try {
  & $PythonExe (Join-Path $RepoRoot "scripts\launch_balance_harness.py") @args
} finally {
  Pop-Location
}
