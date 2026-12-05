# One-time setup (Windows PowerShell). Run from the project root:  .\scripts\windows\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
if (-not (Test-Path .env)) { Copy-Item .env.example .env; Write-Host "Created .env (edit it to add ENTSOE_API_TOKEN / API_KEY if needed)" }
if (-not (Test-Path .venv)) { py -3.12 -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r backend\requirements-dev.txt
if (Get-Command npm -ErrorAction SilentlyContinue) {
  Push-Location frontend; npm install; npm run build; Pop-Location
} else { Write-Host "Node.js not found: skipping frontend build (a prebuilt frontend/dist is included if you only want to run the app)." }
Write-Host "Setup complete."
