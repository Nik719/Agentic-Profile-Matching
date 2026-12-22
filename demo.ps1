# Starts the API and the Streamlit page for a local demo on Windows, each in its own window.
# Loads the keys from .env first, so both windows get them.
# Run from anywhere: powershell -ExecutionPolicy Bypass -File demo.ps1
# Stop the servers by closing their two windows (or Ctrl+C in each).
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

Get-Content .env | Where-Object { $_ -match '^\s*[^#\s].*=' } | ForEach-Object {
    $name, $value = $_ -split '=', 2
    Set-Item "env:$($name.Trim())" $value.Trim().Trim('"')
}
foreach ($key in 'OPENROUTER_API_KEY', 'COHERE_API_KEY', 'API_KEY') {
    if (-not (Get-Item "env:$key" -ErrorAction SilentlyContinue).Value) { throw "$key is missing from .env" }
}
foreach ($port in 8000, 8501) {
    if (Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue) {
        throw "Port $port is already in use. Close the window that is running a server on it, then try again."
    }
}

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$env:API_URL = 'http://127.0.0.1:8000'   # 127.0.0.1, not localhost: avoids a slow IPv6 attempt first

Start-Process powershell -WorkingDirectory $PSScriptRoot -ArgumentList '-NoExit', '-Command',
    "`$host.UI.RawUI.WindowTitle = 'API (port 8000)'; & '$python' -m uvicorn api.main:create_app --factory --workers 1 --host 127.0.0.1 --port 8000"

Write-Host 'Waiting for the API...'
$ready = $false
foreach ($i in 1..60) {
    try { Invoke-RestMethod http://127.0.0.1:8000/health -TimeoutSec 2 | Out-Null; $ready = $true; break } catch { Start-Sleep 1 }
}
if (-not $ready) { throw 'The API did not start within 60 seconds; check its window for the error.' }

Start-Process powershell -WorkingDirectory $PSScriptRoot -ArgumentList '-NoExit', '-Command',
    "`$host.UI.RawUI.WindowTitle = 'Web page (port 8501)'; & '$python' -m streamlit run ui\app.py --server.headless true --server.address localhost --server.port 8501"

Start-Sleep 5
Start-Process 'http://localhost:8501'
Write-Host 'Done. The web page is at http://localhost:8501 (API at http://127.0.0.1:8000).'
