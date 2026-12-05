# Launches backend (serves the built UI at http://localhost:8000) in a new window, then opens the browser.
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Start-Process powershell -ArgumentList "-NoExit","-File","$root\scripts\windows\run-backend.ps1"
Start-Sleep -Seconds 8
Start-Process "http://localhost:8000"
