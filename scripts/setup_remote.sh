#!/usr/bin/env bash
#installazione sul server remoto (Ubuntu/Debian): dipendenze di sistema, ambiente python e llama.cpp
#uso: bash scripts/setup_remote.sh [--cpu] [--skip-apt] [--skip-build] [--llama-dir DIR] [--cuda-arch 89]
#  --cpu          compila llama.cpp senza cuda (nessuna gpu)
#  --skip-apt     non installa i pacchetti di sistema
#  --skip-build   non compila llama.cpp (se è già installato)
#  --llama-dir    dove clonare llama.cpp (default: ~/llama.cpp)
#  --cuda-arch    architettura cuda, es. 80 (A100), 86 (A40/3090), 89 (4090/L40S), 90 (H100); default: native
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

USE_CUDA=1
SKIP_APT=1
SKIP_BUILD=0
LLAMA_DIR="${LLAMA_CPP_DIR:-/storage/borghini/llama.cpp}"
CUDA_ARCH="native"

while [ $# -gt 0 ]; do
  case "$1" in
    --cpu) USE_CUDA=0 ;;
    --skip-apt) SKIP_APT=1 ;;
    --skip-build) SKIP_BUILD=1 ;;
    --llama-dir) LLAMA_DIR="$2"; shift ;;
    --cuda-arch) CUDA_ARCH="$2"; shift ;;
    -h|--help) sed -n 2,9p "$0"; exit 0 ;;
    *) echo "Opzione sconosciuta: $1"; exit 1 ;;
  esac
  shift
done

say() { echo -e "\n\033[1;34m==> $*\033[0m"; }

#serve sudo solo se non siamo già root
SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

#1. pacchetti di sistema
if [ "$SKIP_APT" -eq 0 ]; then
  if command -v apt-get >/dev/null 2>&1; then
    say "Installo i pacchetti di sistema"
    $SUDO apt-get update
    $SUDO apt-get install -y \
      build-essential cmake ninja-build git curl wget unzip rsync pkg-config ccache \
      libcurl4-openssl-dev libssl-dev \
      python3 python3-venv python3-pip \
      tmux htop ncdu
    #nvtop è comodo per vedere la gpu, ma non è presente su tutte le versioni
    $SUDO apt-get install -y nvtop || echo "nvtop non disponibile: userò nvidia-smi"
  else
    echo "apt-get non trovato: installa a mano cmake, git, tmux, python3-venv e un compilatore c++."
  fi
fi

#2. controllo gpu
if [ "$USE_CUDA" -eq 1 ]; then
  say "Controllo gpu e cuda"

  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi non trovato: driver nvidia non installati?"
    echo "Se il server non ha gpu usa: bash scripts/setup_remote.sh --cpu"
    exit 1
  fi

  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

  if ! command -v nvcc >/dev/null 2>&1; then
    #nvcc può esistere in /usr/local/cuda senza essere nel PATH
    if [ -x /usr/local/cuda/bin/nvcc ]; then
      export PATH="/usr/local/cuda/bin:$PATH"
    else
      echo "nvcc (cuda toolkit) non trovato, serve per compilare llama.cpp."
      echo "Su Ubuntu: sudo apt install nvidia-cuda-toolkit"
      echo "oppure il toolkit ufficiale: https://developer.nvidia.com/cuda-downloads"
      exit 1
    fi
  fi

  nvcc --version | tail -2
fi

#3. ambiente python
say "Creo l'ambiente python (.venv)"
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

#4. llama.cpp
if [ "$SKIP_BUILD" -eq 0 ]; then
  say "Scarico llama.cpp in $LLAMA_DIR"

  if [ -d "$LLAMA_DIR/.git" ]; then
    git -C "$LLAMA_DIR" pull --ff-only
  else
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
  fi

  say "Compilo llama-server (può richiedere diversi minuti)"

  CMAKE_ARGS=(-B build -DCMAKE_BUILD_TYPE=Release)

  if [ "$USE_CUDA" -eq 1 ]; then
    CMAKE_ARGS+=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH")
  fi

  (
    cd "$LLAMA_DIR"
    cmake "${CMAKE_ARGS[@]}"
    cmake --build build --config Release -j "$(nproc)" --target llama-server llama-cli
  )
fi

#5. collegamento dell'eseguibile nel progetto
mkdir -p bin
if [ -x "$LLAMA_DIR/build/bin/llama-server" ]; then
  ln -sf "$LLAMA_DIR/build/bin/llama-server" bin/llama-server
  ln -sf "$LLAMA_DIR/build/bin/llama-cli" bin/llama-cli 2>/dev/null || true
  say "Versione installata"
  bin/llama-server --version 2>&1 | head -3 || true
else
  echo "llama-server non trovato in $LLAMA_DIR/build/bin: controlla gli errori della compilazione."
  exit 1
fi

#6. file di configurazione dell'ambiente
if [ ! -f .env ]; then
  cp scripts/env.example .env
  echo "Creato .env: modificalo per HF_HOME, notifiche, ecc."
fi

say "Installazione completata"
cat <<EOF

Prossimi passi:
  source .venv/bin/activate
  python -m sketchbook download-data
  python -m sketchbook download-models --model qwen38_27b
  bash scripts/tmux_session.sh --model qwen38_27b

Dettagli in README_REMOTE.md
EOF
