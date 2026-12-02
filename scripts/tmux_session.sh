#!/usr/bin/env bash
#crea (o riattacca) una sessione tmux con server, esecuzione, monitor, gpu e log
#uso: bash scripts/tmux_session.sh [--model qwen38_27b] [--session vlm] [--autorun "--mode pilot"] [--no-attach] [--kill]
#  --autorun "ARGS"   nella finestra "run" lancia scripts/run_pipeline.sh ARGS (altrimenti resta una shell pronta)
#  --kill             chiude la sessione (e quindi anche il server)
#finestre: 0 server | 1 run | 2 monitor | 3 gpu | 4 log
#per staccarti: Ctrl-b poi d | per tornare: tmux attach -t vlm
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SESSION="vlm"
MODEL="${VLM_MODEL:-}"
AUTORUN=""
ATTACH=1
KILL=0

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift ;;
    --session) SESSION="$2"; shift ;;
    --autorun) AUTORUN="$2"; shift ;;
    --no-attach) ATTACH=0 ;;
    --kill) KILL=1 ;;
    -h|--help) sed -n 2,8p "$0"; exit 0 ;;
    *) echo "Opzione sconosciuta: $1"; exit 1 ;;
  esac
  shift
done

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux non installato: sudo apt install tmux"; exit 1
fi

if [ "$KILL" -eq 1 ]; then
  tmux kill-session -t "$SESSION" 2>/dev/null && echo "Sessione $SESSION chiusa." || echo "Sessione $SESSION non trovata."
  exit 0
fi

attach_session() {
  if [ "$ATTACH" -eq 0 ]; then return; fi
  if [ -n "${TMUX:-}" ]; then tmux switch-client -t "$SESSION"; else tmux attach -t "$SESSION"; fi
}

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "La sessione $SESSION esiste già: mi ricollego."
  attach_session
  exit 0
fi

mkdir -p logs

#comando comune: ambiente python, variabili e modello scelto
PREP="cd '$ROOT' && source .venv/bin/activate && if [ -f .env ]; then set -a; . ./.env; set +a; fi"

if [ -n "$MODEL" ]; then
  PREP="$PREP && export VLM_MODEL='$MODEL'"
fi

#il modello effettivo (per i nomi dei file di log)
MODEL_NAME="$(bash -c "$PREP && python -m sketchbook info" | python3 -c "import json,sys; print(json.load(sys.stdin)['modello'])")"
echo "Modello: $MODEL_NAME"

#finestra 0: server in primo piano, l'output resta visibile e viene salvato in logs/
tmux new-session -d -s "$SESSION" -n server -c "$ROOT"
tmux send-keys -t "$SESSION:server" "$PREP && python -m sketchbook server run 2>&1 | tee -a logs/server_${MODEL_NAME}.log" C-m

#finestra 1: esecuzione degli esperimenti
tmux new-window -t "$SESSION" -n run -c "$ROOT"
tmux send-keys -t "$SESSION:run" "$PREP" C-m

if [ -n "$AUTORUN" ]; then
  tmux send-keys -t "$SESSION:run" "bash scripts/run_pipeline.sh $AUTORUN" C-m
else
  tmux send-keys -t "$SESSION:run" "clear; echo 'Server in avvio nella finestra 0. Comandi utili:'; echo '  python -m sketchbook server wait'; echo '  python -m sketchbook smoke'; echo '  python -m sketchbook run --mode pilot'; echo '  bash scripts/run_pipeline.sh --mode full'" C-m
fi

#finestra 2: monitor che si aggiorna da solo
tmux new-window -t "$SESSION" -n monitor -c "$ROOT"
tmux send-keys -t "$SESSION:monitor" "$PREP && python -m sketchbook monitor --watch 10" C-m

#finestra 3: gpu
tmux new-window -t "$SESSION" -n gpu -c "$ROOT"
if command -v nvtop >/dev/null 2>&1; then
  tmux send-keys -t "$SESSION:gpu" "nvtop" C-m
elif command -v nvidia-smi >/dev/null 2>&1; then
  tmux send-keys -t "$SESSION:gpu" "watch -n 2 nvidia-smi" C-m
else
  tmux send-keys -t "$SESSION:gpu" "htop" C-m
fi

#finestra 4: log dell'esperimento in diretta
tmux new-window -t "$SESSION" -n log -c "$ROOT"
tmux send-keys -t "$SESSION:log" "$PREP && touch logs/run_${MODEL_NAME}.log && tail -n 50 -F logs/run_${MODEL_NAME}.log" C-m

#si parte dalla finestra run
tmux select-window -t "$SESSION:run"

#la scrollback di tmux è corta di default
tmux set-option -t "$SESSION" history-limit 50000 >/dev/null

echo "Sessione tmux '$SESSION' creata. Staccati con Ctrl-b d, ricollegati con: tmux attach -t $SESSION"
attach_session
