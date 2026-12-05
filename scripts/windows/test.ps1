Set-Location (Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) "backend")
& ..\.venv\Scripts\python.exe -m pytest -q
Set-Location ..\frontend; npm run typecheck
