# PowerShell startup script for CropGuard API & Dashboard
# Usage: .\run_demo.ps1

Write-Host "========================================" -ForegroundColor Green
Write-Host "🌾 Starting CropGuard Demonstration... 🌾" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green

# 1. Check if an API server is already running on port 8000
$existingConn = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
$startedProcess = $null

if ($existingConn) {
    Write-Host "`n[1/2] API server already running on port 8000 (PID: $($existingConn.OwningProcess)). Using existing instance." -ForegroundColor Green
} else {
    Write-Host "`n[1/2] Launching CropGuard FastAPI backend on http://127.0.0.1:8000..." -ForegroundColor Cyan
    $startedProcess = Start-Process -FilePath "python" -ArgumentList "-m uvicorn app.main:app --host 127.0.0.1 --port 8000" -PassThru
}

# Wait for API readiness
$retries = 10
$apiReady = $false
while ($retries -gt 0) {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8000/health" -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
        if ($resp.StatusCode -eq 200) {
            $apiReady = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 800
        $retries--
    }
}

if ($apiReady) {
    Write-Host "Backend API is online and healthy!" -ForegroundColor Green
} else {
    Write-Host "Warning: Backend API did not respond on http://127.0.0.1:8000/health in time." -ForegroundColor Yellow
}

# 2. Start Streamlit Dashboard
Write-Host "`n[2/2] Launching CropGuard Streamlit Dashboard on http://localhost:8501..." -ForegroundColor Cyan
Write-Host "Press Ctrl+C in this terminal when finished to exit.`n" -ForegroundColor Yellow

try {
    python -m streamlit run dashboard/app.py
}
finally {
    if ($startedProcess) {
        Write-Host "`nStopping background API server (PID: $($startedProcess.Id))..." -ForegroundColor Red
        Stop-Process -Id $startedProcess.Id -Force -ErrorAction SilentlyContinue
    }
    Write-Host "CropGuard stopped safely." -ForegroundColor Green
}
