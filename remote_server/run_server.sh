#!/bin/bash
# run_server.sh — Remote Inference Server Launcher (Linux/macOS)
# Dat terminal tai thu muc remote_server/ truoc khi chay

VENV_DIR="venv"
CYAN="\033[36m"; GREEN="\033[32m"; YELLOW="\033[33m"; RED="\033[31m"; MAGENTA="\033[35m"; NC="\033[0m"

step() { echo -e "${CYAN}  [>] $1${NC}"; }
ok()   { echo -e "${GREEN}  [+] $1${NC}"; }
warn() { echo -e "${YELLOW}  [!] $1${NC}"; }
fail() { echo -e "${RED}  [x] $1${NC}"; }

echo ""
echo -e "${MAGENTA}=========================================${NC}"
echo -e "${MAGENTA}  Voice Translator — Remote GPU Server   ${NC}"
echo -e "${MAGENTA}=========================================${NC}"
echo ""

# --- 1. Kiem tra Python ---
step "Kiem tra Python..."
if ! command -v python3 &>/dev/null; then
    fail "python3 khong tim thay trong PATH. Hay cai Python 3."
    read -p $'\nNhan Enter de thoat'; exit 1
fi
ok "$(python3 --version)"

# --- 2. Tao venv neu chua co ---
if [ ! -f "$VENV_DIR/bin/activate" ]; then
    step "Tao virtual environment tai '$VENV_DIR'..."
    python3 -m venv "$VENV_DIR" || { fail "Khong the tao venv."; read -p $'\nNhan Enter de thoat'; exit 1; }
    ok "Virtual environment da tao xong."
else
    ok "Virtual environment da ton tai."
fi

# --- 3. Kich hoat venv ---
step "Kich hoat virtual environment..."
source "$VENV_DIR/bin/activate"

# --- 4. Kiem tra va cai PyTorch ---
if pip show torch &>/dev/null; then
    TORCH_VER=$(pip show torch 2>/dev/null | grep "^Version:" | awk '{print $2}')
    ok "PyTorch $TORCH_VER da co san. Bo qua."
else
    step "Chua co PyTorch. Dang xac dinh CUDA version..."
    CUDA_URL="https://download.pytorch.org/whl/cpu"

    if command -v nvidia-smi &>/dev/null; then
        CUDA_LINE=$(nvidia-smi 2>/dev/null | grep "CUDA Version")
        if [[ "$CUDA_LINE" =~ CUDA\ Version:\ ([0-9]+)\.([0-9]+) ]]; then
            CUDA_MAJOR="${BASH_REMATCH[1]}"
            CUDA_MINOR="${BASH_REMATCH[2]}"
            ok "Phat hien CUDA ${CUDA_MAJOR}.${CUDA_MINOR}"

            if   [ "$CUDA_MAJOR" -ge 13 ] || ([ "$CUDA_MAJOR" -eq 12 ] && [ "$CUDA_MINOR" -ge 8 ]); then
                WHL_TAG="cu128"
            elif [ "$CUDA_MAJOR" -eq 12 ] && [ "$CUDA_MINOR" -ge 4 ]; then
                WHL_TAG="cu124"
            elif [ "$CUDA_MAJOR" -eq 12 ]; then
                WHL_TAG="cu121"
            else
                WHL_TAG="cu118"
            fi

            CUDA_URL="https://download.pytorch.org/whl/$WHL_TAG"
            step "Cai PyTorch ($WHL_TAG)..."
        else
            warn "Khong doc duoc CUDA version. Dung CPU version."
        fi
    else
        warn "Khong co nvidia-smi. Dung CPU-only PyTorch."
    fi

    pip install torch torchaudio --index-url "$CUDA_URL" || {
        fail "Cai PyTorch that bai."
        read -p $'\nNhan Enter de thoat'; exit 1
    }
    ok "PyTorch da cai xong."
fi

# --- 5. Cai cac thu vien tu requirements.txt ---
step "Cap nhat thu vien tu requirements.txt..."
pip install -r requirements.txt --quiet || {
    fail "Cai dependency that bai."
    read -p $'\nNhan Enter de thoat'; exit 1
}
ok "Tat ca thu vien san sang."

# --- 6. Doc port tu config.json ---
PORT=8765
if [ -f "config.json" ]; then
    PORT=$(python3 -c "import json; print(json.load(open('config.json')).get('port', 8765))" 2>/dev/null || echo 8765)
fi

# --- 7. Set PYTHONPATH va khoi dong server ---
export PYTHONPATH="$(dirname "$(pwd)")"

echo ""
echo -e "${MAGENTA}=========================================${NC}"
ok "Server lang nghe tren http://0.0.0.0:$PORT"
warn "Nhan Ctrl+C de dung."
echo -e "${MAGENTA}=========================================${NC}"
echo ""

uvicorn server:app --host 0.0.0.0 --port "$PORT" --log-level info

echo ""
ok "Server da dung."
