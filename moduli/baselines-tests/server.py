#gestione di llama-server: ricerca dei file, comando, avvio, stop e controllo di stato
#python -m sketchbook server [cmd|run|start|stop|status|wait]
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests

from .common import Context, setup_logging


def as_list(value):

    if value is None:
        return []

    return [value] if isinstance(value, str) else list(value)


#verifica che tutti i pezzi di un modello diviso in più file (-00001-of-00004.gguf) siano presenti
def check_shards(path):

    path = Path(path)
    match = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path.name)

    if not match:
        return

    total = int(match.group(2))
    prefix = path.name[:match.start()]

    missing = []

    for index in range(1, total + 1):
        shard = path.parent / f"{prefix}-{index:05d}-of-{total:05d}.gguf"

        if not shard.is_file():
            missing.append(shard.name)

    if missing:
        raise FileNotFoundError(
            f"Il modello è diviso in {total} file ma ne mancano alcuni: {missing}. "
            "Ripeti il download (python -m sketchbook download-models) "
            "e controlla nella model card di Unsloth se il layout dei file è cambiato."
        )


def find_model_file(ctx, path_key, file_key):

    model_info = ctx.model_info

    #se nel yaml è indicato un percorso diretto utilizziamo quello
    configured_path = model_info.get(path_key)

    if configured_path:
        path = Path(configured_path).expanduser()

        if not path.is_absolute():
            path = ctx.root / path

        if not path.is_file():
            raise FileNotFoundError(f"File non trovato: {path}")

        return path

    #altrimenti cerchiamo il file nella cache hugging face
    #model_file può essere una lista di pattern: vale il primo che trova un file
    snapshot_dir = ctx.hf_hub_dir / model_info["repo"] / "snapshots"
    patterns = as_list(model_info[file_key])

    for pattern in patterns:

        matches = [
            path for path in snapshot_dir.glob(f"*/{pattern}")
            if path.is_file()
        ]

        if matches:
            #se ci sono più snapshot scegliamo quello modificato più di recente
            matches.sort(key=lambda path: path.stat().st_mtime, reverse=True)
            return matches[0]

    raise FileNotFoundError(
        f"File non trovato: {patterns}\n"
        f"Percorso controllato: {snapshot_dir}\n"
        "Hai già scaricato il modello? python -m sketchbook download-models"
    )


#individuiamo modello e proiettore multimodale
def resolve_model_files(ctx):

    model_path = find_model_file(ctx, "model_path", "model_file")
    mmproj_path = find_model_file(ctx, "mmproj_path", "mmproj_file")

    check_shards(model_path)

    return model_path, mmproj_path


#cerchiamo l'eseguibile: prima nel PATH, poi nelle posizioni create dallo script di setup
def resolve_executable(ctx):

    parts = shlex.split(ctx.server["executable"])
    name = parts[0]

    found = shutil.which(name)

    if not found:

        candidates = []

        if os.environ.get("LLAMA_CPP_DIR"):
            candidates.append(Path(os.environ["LLAMA_CPP_DIR"]).expanduser() / "build" / "bin" / name)

        candidates += [
            ctx.root / "bin" / name,
            Path.home() / "llama.cpp" / "build" / "bin" / name
        ]

        for candidate in candidates:
            if candidate.is_file():
                found = str(candidate)
                break

    if not found:
        raise FileNotFoundError(
            f"{name} non trovato. Esegui scripts/setup_remote.sh oppure imposta LLAMA_CPP_DIR."
        )

    return [found] + parts[1:]


#prepariamo il comando per avviare il server
def build_command(ctx):

    server_config = ctx.server
    model_path, mmproj_path = resolve_model_files(ctx)

    server_command = resolve_executable(ctx) + [
        "-m", str(model_path),
        "--mmproj", str(mmproj_path),
        "--host", str(server_config["host"]),
        "--port", str(int(server_config["port"])),
        "-c", str(int(server_config["context_size"])),
        "-ngl", str(server_config["gpu_layers"]),
        "-np", str(int(server_config.get("parallel", 1))),

        #il nome con cui il modello compare nelle api e nei risultati
        "-a", ctx.active_model
    ]

    if server_config.get("cpu_threads"):
        server_command.extend(["-t", str(int(server_config["cpu_threads"]))])

    if server_config.get("flash_attn"):
        server_command.extend(["-fa", str(server_config["flash_attn"])])

    #più gpu: come ripartire il modello (layer = a blocchi di layer, row, none) e in che proporzioni
    if server_config.get("split_mode"):
        server_command.extend(["-sm", str(server_config["split_mode"])])

    if server_config.get("tensor_split"):
        server_command.extend(["-ts", str(server_config["tensor_split"])])

    #quantizzazione della kv cache
    if server_config.get("cache_type_k"):
        server_command.extend(["-ctk", str(server_config["cache_type_k"])])

    if server_config.get("cache_type_v"):
        server_command.extend(["-ctv", str(server_config["cache_type_v"])])

    #impostiamo il proiettore multimodale
    if server_config["mmproj_offload"]:
        server_command.append("--mmproj-offload")
    else:
        server_command.append("--no-mmproj-offload")

    #moe: esperti in ram, utile per i modelli che non stanno interi in gpu
    if server_config.get("cpu_moe"):
        server_command.append("--cpu-moe")
    elif server_config.get("n_cpu_moe") is not None:
        server_command.extend(["--n-cpu-moe", str(int(server_config["n_cpu_moe"]))])

    if server_config.get("fit") is not None:
        server_command.extend(["--fit", "on" if server_config["fit"] else "off"])

    if server_config.get("metrics"):
        server_command.append("--metrics")

    if ctx.api_key:
        server_command.extend(["--api-key", ctx.api_key])

    #impostiamo il ragionamento
    if ctx.experiment["thinking_enabled"]:
        server_command.extend([
            "--reasoning", "on",
            "--reasoning-budget", str(int(server_config["reasoning_budget"])),
            "--reasoning-budget-message", server_config["reasoning_budget_message"]
        ])
    else:
        server_command.extend(["--reasoning", "off"])

    server_command.extend(str(arg) for arg in as_list(server_config.get("extra_args")))

    return server_command


def command_for_display(command, ctx):

    #nasconde la chiave api quando il comando viene stampato
    shown = list(command)

    if ctx.api_key and "--api-key" in shown:
        shown[shown.index("--api-key") + 1] = "***"

    return shlex.join(shown)


def pid_file(ctx):
    return ctx.logs_dir / "server.pid"


def process_alive(pid):

    try:
        os.kill(pid, 0)
        return True

    except (ProcessLookupError, PermissionError):
        return False


def read_pid(ctx):

    path = pid_file(ctx)

    if not path.is_file():
        return None

    try:
        pid = int(path.read_text().strip())
    except ValueError:
        return None

    return pid if process_alive(pid) else None


#stato del server: 200 = pronto, 503 = sta caricando il modello
def health(ctx):

    try:
        response = requests.get(ctx.health_url, headers=ctx.headers(), timeout=5)
        return response.status_code

    except requests.exceptions.RequestException:
        return None


#nome del modello caricato nel server
def server_model_name(ctx):

    response = requests.get(f"{ctx.base_url}/models", headers=ctx.headers(), timeout=10)
    response.raise_for_status()

    available_models = response.json().get("data", [])

    if not available_models:
        raise RuntimeError("Nessun modello disponibile nel server.")

    return available_models[0]["id"]


def wait_ready(ctx, logger, process=None):

    timeout = int(ctx.server.get("startup_timeout", 1800))
    start = time.time()
    last_report = 0

    while time.time() - start < timeout:

        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"llama-server si è fermato (codice {process.returncode}). "
                f"Guarda il log in {ctx.logs_dir}/server_{ctx.active_model}.log"
            )

        if health(ctx) == 200:
            logger.info(f"Server pronto dopo {int(time.time() - start)} secondi.")
            return True

        if time.time() - last_report > 30:
            logger.info(f"Caricamento del modello in corso... ({int(time.time() - start)}s)")
            last_report = time.time()

        time.sleep(3)

    raise TimeoutError(f"Il server non è pronto dopo {timeout} secondi.")


#avvio in background: sopravvive alla chiusura della sessione ssh
def start(ctx, wait=True):

    logger = setup_logging("server", ctx.logs_dir)

    if health(ctx) == 200:
        logger.info("Il server è già attivo, non faccio nulla.")
        return None

    if read_pid(ctx):
        logger.info("Esiste già un processo llama-server (sta forse ancora caricando).")
        if wait:
            wait_ready(ctx, logger)
        return None

    command = build_command(ctx)
    ctx.make_dirs()

    log_path = ctx.logs_dir / f"server_{ctx.active_model}.log"
    logger.info("Comando:\n" + command_for_display(command, ctx))
    logger.info(f"Log del server: {log_path}")

    log_file = open(log_path, "a", encoding="utf-8")

    process = subprocess.Popen(
        command,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True
    )

    pid_file(ctx).write_text(str(process.pid))

    if wait:
        wait_ready(ctx, logger, process)

    return process


#avvio in primo piano: pensato per una finestra tmux, Ctrl-C ferma il server
def run_foreground(ctx):

    command = build_command(ctx)
    ctx.make_dirs()

    print("Comando:\n" + command_for_display(command, ctx) + "\n", flush=True)

    process = subprocess.Popen(command)
    pid_file(ctx).write_text(str(process.pid))

    try:
        return process.wait()

    except KeyboardInterrupt:
        process.send_signal(signal.SIGINT)
        return process.wait()

    finally:
        pid_file(ctx).unlink(missing_ok=True)


def stop(ctx):

    logger = setup_logging("server", ctx.logs_dir)
    pid = read_pid(ctx)

    if not pid:
        logger.info("Nessun server avviato da questo progetto.")
        pid_file(ctx).unlink(missing_ok=True)
        return

    logger.info(f"Fermo llama-server (pid {pid})")
    os.kill(pid, signal.SIGTERM)

    for _ in range(30):

        if not process_alive(pid):
            break

        time.sleep(1)

    else:
        logger.warning("Il processo non risponde, uso SIGKILL.")
        os.kill(pid, signal.SIGKILL)

    pid_file(ctx).unlink(missing_ok=True)
    logger.info("Server fermato.")


def status(ctx):

    code = health(ctx)
    pid = read_pid(ctx)

    states = {200: "PRONTO", 503: "CARICAMENTO MODELLO"}

    print(f"Modello attivo (config): {ctx.active_model}")
    print(f"Indirizzo: {ctx.base_url}")
    print(f"Processo: {'pid ' + str(pid) if pid else 'non trovato'}")
    print(f"Stato http: {states.get(code, 'NON RAGGIUNGIBILE')} ({code})")

    if code == 200:
        try:
            print(f"Modello caricato: {server_model_name(ctx)}")
        except Exception as error:
            print(f"Impossibile leggere /v1/models: {error}")

    return code == 200


def run(action, model=None):

    ctx = Context(model=model)

    if action == "cmd":
        print(command_for_display(build_command(ctx), ctx))

    elif action == "run":
        sys.exit(run_foreground(ctx))

    elif action == "start":
        start(ctx, wait=True)

    elif action == "stop":
        stop(ctx)

    elif action == "status":
        sys.exit(0 if status(ctx) else 1)

    elif action == "wait":
        wait_ready(ctx, setup_logging("server", ctx.logs_dir))

    else:
        raise ValueError(f"Azione sconosciuta: {action}")
