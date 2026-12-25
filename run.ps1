# Start the Streamlit app with the project's virtual environment.
# Run from this folder with:   .\run.ps1
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Host "No .venv found yet - running setup.ps1 first ..."
    & (Join-Path $ProjectRoot "setup.ps1")
}

$env:PYTHONIOENCODING = "utf-8"
Write-Host "Starting the app. Open the URL that Streamlit prints below (usually http://localhost:8501)."
Write-Host "Press Ctrl+C in this window to stop the app."
& $Python -m streamlit run app.py
