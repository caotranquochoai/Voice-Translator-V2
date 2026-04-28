# run_server.ps1 — Remote Inference Server Launcher (Windows)
# Dat terminal tai thu muc remote_server/ truoc khi chay

$VenvDir = "venv"

# --- Helper functions ---
function Write-Step { param($msg) Write-Host "  [>] $msg" -ForegroundColor Cyan }
function Write-OK   { param($msg) Write-Host "  [+] $msg" -ForegroundColor Green }
function Write-Warn { param($msg) Write-Host "  [!] $msg" -ForegroundColor Yellow }
function Write-Fail { param($msg) Write-Host "  [x] $msg" -ForegroundColor Red }

Write-Host ""
Write-Host "=========================================" -ForegroundColor Magenta
Write-Host "  Voice Translator - Remote GPU Server   " -ForegroundColor Magenta
Write-Host "=========================================" -ForegroundColor Magenta
Write-Host ""

# --- 1. Kiem tra Python ---
Write-Step "Kiem tra Python..."
try {
    $pyVer = python --version 2>&1
    Write-OK "$pyVer"
} catch {
    Write-Fail "Python khong tim thay trong PATH."
    Read-Host "`nNhan Enter de thoat"; exit 1
}

# --- 2. Tao venv neu chua co ---
if (-not (Test-Path "$VenvDir\Scripts\Activate.ps1")) {
    Write-Step "Tao virtual environment tai '$VenvDir'..."
    python -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) {
        Write-Fail "Khong the tao virtual environment."
        Read-Host "`nNhan Enter de thoat"; exit 1
    }
    Write-OK "Virtual environment da tao xong."
} else {
    Write-OK "Virtual environment da ton tai."
}

# --- 3. Kich hoat venv ---
Write-Step "Kich hoat virtual environment..."
& "$VenvDir\Scripts\Activate.ps1"

# --- 4. Kiem tra va cai PyTorch ---
$torchInfo = pip show torch 2>$null
if ($torchInfo) {
    $torchVersion = ($torchInfo | Select-String "^Version:").ToString().Split(":")[1].Trim()
    Write-OK "PyTorch $torchVersion da co san. Bo qua."
} else {
    Write-Step "Chua co PyTorch. Dang xac dinh CUDA version..."
    $cudaUrl = "https://download.pytorch.org/whl/cpu"
    $nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue

    if ($nvidiaSmi) {
        $nvOut = nvidia-smi 2>$null
        $cudaLine = ($nvOut | Where-Object { $_ -match "CUDA Version" }) -join ""
        if ($cudaLine -match "CUDA Version:\s*(\d+)\.(\d+)") {
            $cudaMajor = [int]$Matches[1]; $cudaMinor = [int]$Matches[2]
            Write-OK "Phat hien CUDA $($cudaMajor).$($cudaMinor)"
            if     ($cudaMajor -ge 13 -or ($cudaMajor -eq 12 -and $cudaMinor -ge 8)) { $whlTag = "cu128" }
            elseif ($cudaMajor -eq 12 -and $cudaMinor -ge 4)                          { $whlTag = "cu124" }
            elseif ($cudaMajor -eq 12)                                                { $whlTag = "cu121" }
            else                                                                       { $whlTag = "cu118" }
            $cudaUrl = "https://download.pytorch.org/whl/$whlTag"
            Write-Step "Cai PyTorch ($whlTag)..."
        } else {
            Write-Warn "Khong doc duoc CUDA version. Dung CPU version."
        }
    } else {
        Write-Warn "Khong co nvidia-smi. Dung CPU-only PyTorch."
    }

    pip install torch torchaudio --index-url $cudaUrl
    if ($LASTEXITCODE -ne 0) {
        Write-Fail "Cai PyTorch that bai."
        Read-Host "`nNhan Enter de thoat"; exit 1
    }
    Write-OK "PyTorch da cai xong."
}

# --- 5. Cai cac thu vien tu requirements.txt ---
Write-Step "Cap nhat thu vien tu requirements.txt..."
pip install -r requirements.txt --quiet
if ($LASTEXITCODE -ne 0) {
    Write-Fail "Cai dependency that bai."
    Read-Host "`nNhan Enter de thoat"; exit 1
}
Write-OK "Tat ca thu vien san sang."

# --- 6. Doc port tu config.json ---
$port = 8765
if (Test-Path "config.json") {
    $cfg = Get-Content "config.json" | ConvertFrom-Json
    if ($cfg.port) { $port = $cfg.port }
}

# --- 7. Set PYTHONPATH va khoi dong server ---
$env:PYTHONPATH = (Get-Item "..").FullName

Write-Host ""
Write-Host "=========================================" -ForegroundColor Magenta
Write-OK "Server lang nghe tren http://0.0.0.0:$port"
Write-Warn "Nhan Ctrl+C de dung."
Write-Host "=========================================" -ForegroundColor Magenta
Write-Host ""

uvicorn server:app --host 0.0.0.0 --port $port --log-level info

Write-Host ""
Write-OK "Server da dung."
Read-Host "Nhan Enter de thoat"
