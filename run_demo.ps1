# PowerShell startup script for CropGuard API & Dashboard
# Usage: .\run_demo.ps1

Write-Host "========================================" -ForegroundColor Green
Write-Host "🌾 Starting CropGuard Demonstration... 🌾" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green

# 1. Start FastAPI backend server in background
Write-Host "`n[1/2] Launching CropGuard FastAPI backend on http://127.0.0.1:8000..." -ForegroundColor Cyan
$apiProcess = Start-Process -FilePath "python" -ArgumentList "-m uvicorn app.main:app --host 127.0.0.1 --port 8000" -PassThru

Start-Sleep -Seconds 2

# 2. Start Streamlit Dashboard
Write-Host "`n[2/2] Launching CropGuard Streamlit Dashboard on http://localhost:8501..." -ForegroundColor Cyan
Write-Host "Press Ctrl+C in this terminal when finished to exit.`n" -ForegroundColor Yellow

try {
    python -m streamlit run dashboard/app.py
}
finally {
    Write-Host "`nStopping background API server (PID: $($apiProcess.Id))..." -ForegroundColor Red
    Stop-Process -Id $apiProcess.Id -Force -ErrorAction SilentlyContinue
    Write-Host "CropGuard stopped safely." -ForegroundColor Green
}
