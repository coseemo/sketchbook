#!/usr/bin/env bash
#aspetta il server, controlla che funzioni ed esegue i test
#uso: bash scripts/run_pipeline.sh [opzioni di "python -m sketchbook run"]
#es.: bash scripts/run_pipeline.sh --mode pilot
#     bash scripts/run_pipeline.sh --tests 1 2 --resume
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# shellcheck disable=SC1091
source .venv/bin/activate

#carichiamo le variabili d'ambiente (HF_HOME, notifiche, ...)
if [ -f .env ]; then set -a; . ./.env; set +a; fi

#se la finestra "run" parte mentre il modello si sta ancora caricando, aspettiamo
python -m sketchbook server wait
python -m sketchbook smoke
#in modalità full il test 2 deve includere tutte le immagini, non il campione da 100 richieste
RUN_ARGS=("$@")
FULL_MODE=0
TEST2_SCOPE_SET=0
for ((i = 0; i < ${#RUN_ARGS[@]}; i++)); do
  case "${RUN_ARGS[i]}" in
    --mode=full) FULL_MODE=1 ;;
    --mode)
      if [[ "${RUN_ARGS[i+1]:-}" == "full" ]]; then FULL_MODE=1; fi
      ;;
    --test2-scope|--test2-scope=*) TEST2_SCOPE_SET=1 ;;
  esac
done
if [[ "$FULL_MODE" -eq 1 && "$TEST2_SCOPE_SET" -eq 0 ]]; then
  RUN_ARGS+=(--test2-scope full)
fi
python -m sketchbook run "${RUN_ARGS[@]}"

#il test 2 non richiede revisioni manuali: le sue metriche si possono calcolare subito
python -m sketchbook metrics --test 2 || echo "metriche del test 2 non calcolate (vedi sopra)"
