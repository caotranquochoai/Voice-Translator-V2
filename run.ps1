# run.ps1 — Voice Translator App Launcher
# Tu dong tao venv, cai PyTorch dung CUDA version, va khoi dong app

$VenvDir = ".venv"

# --- Helper functions ---
function Write-Step { param($msg) Write-Host "  [>] $msg" -ForegroundColor Cyan }
function Write-OK   { param($msg) Write-Host "  [+] $msg" -ForegroundColor Green }
function Write-Warn { param($msg) Write-Host "  [!] $msg" -ForegroundColor Yellow }
function Write-Fail { param($msg) Write-Host "  [x] $msg" -ForegroundColor Red }

Write-Host ""
Write-Host "=======================================" -ForegroundColor Magenta
Write-Host "   Voice Translator - App Launcher     " -ForegroundColor Magenta
Write-Host "=======================================" -ForegroundColor Magenta
Write-Host ""

# --- 1. Kiem tra Python ---
Write-Step "Kiem tra Python..."
try {
    $pyVer = python --version 2>&1
    Write-OK "$pyVer"
} catch {
    Write-Fail "Python khong tim thay trong PATH. Hay cai Python va them vao PATH."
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
    # Lay version dang cai
    $torchVersion = ($torchInfo | Select-String "^Version:").ToString().Split(":")[1].Trim()
    Write-OK "PyTorch $torchVersion da co san. Bo qua cai dat."
} else {
    Write-Step "Chua co PyTorch. Dang xac dinh GPU va CUDA version..."

    $cudaUrl = "https://download.pytorch.org/whl/cpu"
    $nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue

    if ($nvidiaSmi) {
        # Doc CUDA version truc tiep tu nvidia-smi (dong "CUDA Version: X.Y")
        $nvOut = nvidia-smi 2>$null
        $cudaLine = ($nvOut | Where-Object { $_ -match "CUDA Version" }) -join ""
        if ($cudaLine -match "CUDA Version:\s*(\d+)\.(\d+)") {
            $cudaMajor = [int]$Matches[1]
            $cudaMinor = [int]$Matches[2]
            Write-OK "Phat hien CUDA $($cudaMajor).$($cudaMinor)"

            # Map CUDA driver version -> PyTorch whl tag
            if ($cudaMajor -ge 13) {
                $whlTag = "cu130"   # CUDA 13.x (RTX 5060 Ti va moi hon)
            } elseif ($cudaMajor -eq 12 -and $cudaMinor -ge 8) {
                $whlTag = "cu128"   # Blackwell (RTX 50xx), CUDA 12.8
            } elseif ($cudaMajor -eq 12 -and $cudaMinor -ge 4) {
                $whlTag = "cu124"   # Ada Lovelace (RTX 40xx), CUDA 12.4+
            } elseif ($cudaMajor -eq 12) {
                $whlTag = "cu121"   # CUDA 12.0 - 12.3
            } else {
                $whlTag = "cu118"   # CUDA 11.x
            }

            $cudaUrl = "https://download.pytorch.org/whl/$whlTag"
            Write-Step "Cai PyTorch ($whlTag) tu $cudaUrl..."
        } else {
            Write-Warn "Khong doc duoc CUDA version tu nvidia-smi. Dung CPU version."
        }
    } else {
        # Kiem tra AMD GPU
        $amdGpu = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue |
                  Where-Object { $_.Name -match "AMD|Radeon" }
        if ($amdGpu) {
            Write-Warn "AMD GPU phat hien ($($amdGpu[0].Name)). Windows chi ho tro CPU PyTorch."
        } else {
            Write-Warn "Khong co GPU roi rac. Dung CPU-only PyTorch."
        }
    }

    # Cai torch + torchvision + torchaudio cung CUDA index de tranh ABI mismatch
    pip install torch torchvision torchaudio --index-url $cudaUrl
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
    Write-Warn "Khong the cai day du dependency tu requirements.txt."
    Write-Warn "Mot so goi AI/ML dang binary lon nhu onnxruntime, torch, CUDA wheel co the bi antivirus chan hoac bao nham."
    Write-Warn "Script se BO QUA loi cai dat dependency va tiep tuc khoi dong app."
    Write-Warn "Neu app bao thieu module hoac mot engine khong hoat dong, hay xem README.md cac muc:"
    Write-Warn "   - Khac phuc loi thuong gap"
    Write-Warn "   - Bao mat API key"
    Write-Warn "   - Cau hinh Qwen3-ASR local"
    Write-Warn "   - Cau hinh VieNeu-TTS-v2-Turbo local"
    Write-Warn "Goi y tu khac phuc thu cong:"
    Write-Warn "   pip cache purge"
    Write-Warn "   pip install --no-cache-dir --index-url https://pypi.org/simple onnxruntime==1.23.2"
    Write-Warn "   pip install -r requirements.txt"
    Write-Warn "Khong nen tat antivirus vinh vien; neu bi canh bao, hay kiem tra nguon PyPI/hash/VirusTotal theo README.md."
} else {
    Write-OK "Tat ca thu vien san sang."
}

# --- 6. Kiem tra va cai VieNeu Turbo v2 ---
Write-Step "Kiem tra VieNeu Turbo v2..."
$vieneuInfo = pip show vieneu 2>$null
if ($vieneuInfo) {
    $vieneuVersion = ($vieneuInfo | Select-String "^Version:").ToString().Split(":")[1].Trim()
    Write-OK "vieneu $vieneuVersion da co san."
} else {
    Write-Step "Chua co vieneu. Dang cai dat VieNeu-TTS-v2-Turbo..."
    pip install vieneu --quiet
    if ($LASTEXITCODE -ne 0) {
        Write-Warn "Cai vieneu that bai lan 1. Thu lai voi index-url du phong (llama-cpp-python prebuilt CPU)..."
        pip install vieneu --quiet `
            --extra-index-url https://pnnbao97.github.io/llama-cpp-python-v0.3.16/cpu/
        if ($LASTEXITCODE -ne 0) {
            Write-Warn "Khong the cai vieneu tu dong. Ban co the chay thu cong:"
            Write-Warn "   pip install vieneu"
            Write-Warn "VieNeu Turbo se khong hoat dong nhung app van chay binh thuong."
        } else {
            Write-OK "vieneu da cai xong (qua index-url du phong)."
        }
    } else {
        Write-OK "vieneu da cai xong."
        Write-Warn "Luu y: De dung GPU (CUDA) voi VieNeu Turbo, can cai them (chay trong PowerShell):"
        Write-Warn '   $env:CMAKE_ARGS = "-DGGML_CUDA=on"; pip install llama-cpp-python --no-cache-dir'
        Write-Warn "   pip install onnxruntime-gpu"
        Write-Warn "   pip uninstall onnxruntime -y   # Go ban CPU neu xung dot"
    }
}

Write-Host ""
Write-Host "=======================================" -ForegroundColor Magenta
Write-OK "Dang khoi dong Voice Translator..."
Write-Host "=======================================" -ForegroundColor Magenta
Write-Host ""

python app.py

Write-Host ""
Write-OK "Ung dung da ket thuc."
Read-Host "Nhan Enter de thoat"
