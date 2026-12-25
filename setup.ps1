# One-time setup for the Prescription Recognition project (Windows PowerShell).
# Creates a private virtual environment in .venv and installs requirements.txt
# Run from this folder with:   .\setup.ps1
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    Write-Host "Creating a virtual environment in .venv ..."
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py) {
        & py -3.14 -m venv .venv
        if ($LASTEXITCODE -ne 0) { & py -m venv .venv }
    } else {
        & python -m venv .venv
    }
    if (-not (Test-Path $Python)) {
        throw "Could not create the virtual environment. Install Python 3.10-3.14 and run setup.ps1 again."
    }
}

Write-Host "Installing packages from requirements.txt (the first run takes a few minutes) ..."
$env:PYTHONIOENCODING = "utf-8"
& $Python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    throw "pip install failed. Check your internet connection and run setup.ps1 again."
}

$model = Join-Path $ProjectRoot "model\prescription_cnn_model.keras"
$labels = Join-Path $ProjectRoot "model\prescription_cnn_labels.json"
if (-not (Test-Path $model)) { Write-Warning "Missing model file: $model" }
if (-not (Test-Path $labels)) { Write-Warning "Missing labels file: $labels" }

Write-Host ""
Write-Host "Setup finished. Start the app with:  .\run.ps1"
