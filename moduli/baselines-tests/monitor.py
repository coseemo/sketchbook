#riepilogo dello stato del server e degli esperimenti, senza dover guardare i log
#python -m sketchbook monitor [--watch 10]
import json
import os
import shutil
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from .common import Context, read_jsonl
from .server import health, read_pid, server_model_name


def bar(done, total, width=30):

    if not total:
        return "[" + " " * width + "]"

    filled = int(width * done / total)

    return "[" + "#" * filled + "-" * (width - filled) + "]"


def human_time(seconds):

    seconds = int(max(0, seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)

    if hours:
        return f"{hours}h {minutes:02d}m"

    return f"{minutes}m {secs:02d}s"


def alive(pid):

    try:
        os.kill(int(pid), 0)
        return True

    except (ProcessLookupError, PermissionError, TypeError, ValueError):
        return False


def gpu_lines():

    if not shutil.which("nvidia-smi"):
        return ["GPU: nvidia-smi non disponibile"]

    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits"
            ],
            capture_output=True, text=True, timeout=10
        ).stdout.strip().splitlines()

    except Exception as error:
        return [f"GPU: errore nvidia-smi ({error})"]

    lines = []

    for index, row in enumerate(output):
        name, used, total, util, temp = [value.strip() for value in row.split(",")]
        lines.append(f"GPU {index}: {name} | memoria {used}/{total} MiB | utilizzo {util}% | {temp}°C")

    return lines


def tail(path, count):

    path = Path(path)

    if not path.is_file():
        return []

    with open(path, "r", encoding="utf-8", errors="replace") as file:
        return file.read().splitlines()[-count:]


def render(ctx):

    lines = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines.append(f"=== MONITOR VLM - {now} ===")

    #server
    code = health(ctx)
    pid = read_pid(ctx)
    states = {200: "PRONTO", 503: "CARICAMENTO MODELLO"}

    lines.append(f"\nSERVER: {states.get(code, 'NON RAGGIUNGIBILE')} | pid: {pid or '-'} | {ctx.base_url}")

    if code == 200:
        try:
            lines.append(f"Modello caricato: {server_model_name(ctx)}")
        except Exception:
            pass

    lines += [""] + gpu_lines()

    #esperimenti di tutti i modelli
    state_files = sorted(ctx.experiments_dir.glob("*/run_state.json"))

    if not state_files:
        lines.append("\nNessun run trovato in " + str(ctx.experiments_dir))

    for state_file in state_files:

        try:
            state = json.loads(state_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue

        running = alive(state.get("pid")) and not state.get("finished")

        if state.get("finished"):
            label = "COMPLETATO"
        elif state.get("error"):
            label = "FERMO: " + str(state["error"])[:80]
        elif running:
            label = "IN ESECUZIONE"
        else:
            label = "NON ATTIVO (processo terminato)"

        lines.append(f"\nMODELLO {state['model']} | modalità {state['mode']} | {label}")
        lines.append(f"Avviato: {state['started_at']} | ultimo aggiornamento: {state['updated_at']}")

        for test_name, entry in state.get("tests", {}).items():

            done = entry.get("done", 0)
            total = entry.get("total", 0)

            row = f"  {test_name:<32} {bar(done, total)} {done}/{total}"

            #stima del tempo rimanente dalla durata media delle ultime richieste
            result_file = entry.get("file")
            records = []

            if result_file and Path(result_file).is_file():
                try:
                    records = read_jsonl(result_file)
                except ValueError:
                    records = []

            if records and not entry.get("finished") and total > done:
                recent = [r.get("elapsed_seconds") or 0 for r in records[-10:]]
                average = sum(recent) / len(recent)
                workers = max(1, int(ctx.experiment.get("workers", 1)))
                row += f" | media {average:.1f}s/richiesta | ETA {human_time(average * (total - done) / workers)}"

            elif entry.get("finished"):
                row += " | finito"

            lines.append(row)

            if records:
                counts = Counter(r.get("status") for r in records)
                lines.append("      stati: " + ", ".join(f"{k}={v}" for k, v in counts.items()))

                tokens = [
                    (r.get("timings") or {}).get("predicted_per_second")
                    for r in records[-5:]
                ]
                tokens = [t for t in tokens if t]

                if tokens:
                    lines.append(f"      velocità generazione: {sum(tokens) / len(tokens):.1f} token/s (ultime richieste)")

        log_path = ctx.logs_dir / f"run_{state['model']}.log"
        last = tail(log_path, 4)

        if last:
            lines.append("  ultime righe del log:")
            lines += ["    " + line[:160] for line in last]

    return "\n".join(lines)


def run(watch=None, model=None):

    ctx = Context(model=model)

    if not watch:
        print(render(ctx))
        return

    try:
        while True:
            os.system("clear")
            print(render(ctx))
            print(f"\n(aggiornamento ogni {watch}s, Ctrl-C per uscire)")
            time.sleep(watch)

    except KeyboardInterrupt:
        pass
