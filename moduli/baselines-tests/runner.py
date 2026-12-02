#esegue uno o più test in sequenza e tiene aggiornato un file di stato leggibile dal monitor
#python -m sketchbook run --tests 1 2 3 4 [--mode pilot|full] [--resume]
import json
import os
import signal
import time
import traceback
from datetime import datetime
import threading
from threading import Lock

from .common import Context, setup_logging
from .experiments import test1, test2, test3, test4
from .experiments.client import run_test
from .notify import notify
from .server import health

TESTS = {
    "1": test1,
    "2": test2,
    "3": test3,
    "4": test4
}


#file di stato: scritto in modo atomico, così il monitor non legge mai un file a metà
class RunState:

    def __init__(self, ctx):

        self.path = ctx.model_results_dir / "run_state.json"

        #con più worker il file di stato viene aggiornato da thread diversi
        self.lock = Lock()
        self.state = {
            "model": ctx.active_model,
            "model_label": ctx.model_label,
            "mode": ctx.experiment["run_mode"],
            "pid": os.getpid(),
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "updated_at": None,
            "current_test": None,
            "finished": False,
            "error": None,
            "tests": {}
        }

    def save(self):

        with self.lock:
            self._write()

    def _write(self):

        self.state["updated_at"] = datetime.now().isoformat(timespec="seconds")

        temporary = self.path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        temporary.write_text(json.dumps(self.state, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self.path)

    def progress(self, test_name, done, total, result_path):

        with self.lock:

            entry = self.state["tests"].setdefault(test_name, {"started_at": datetime.now().isoformat(timespec="seconds")})

            #con più worker i conteggi possono arrivare fuori ordine: teniamo il massimo
            entry.update({
                "done": max(done, entry.get("done", 0)),
                "total": total,
                "file": str(result_path),
                "updated_at": datetime.now().isoformat(timespec="seconds")
            })

            self.state["current_test"] = test_name
            self._write()


class Interrupted(Exception):
    pass


def run(tests, model=None, mode=None, resume=False, retry_invalid=False, workers=None, test2_scope=None):

    ctx = Context(model=model, mode=mode)
    ctx.make_dirs()

    if workers:
        ctx.experiment["workers"] = int(workers)

    if test2_scope is not None:
        ctx.experiment["test2_scope"] = test2_scope
    elif ctx.experiment["run_mode"] == "full":
        #in full il test 2 include tutte le immagini, salvo override esplicito
        ctx.experiment["test2_scope"] = "full"

    logger = setup_logging(f"run_{ctx.active_model}", ctx.logs_dir)

    #se la connessione ssh cade il run deve continuare comunque
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def on_terminate(signum, frame):
        raise Interrupted(f"Interrotto dal segnale {signum}")

    signal.signal(signal.SIGTERM, on_terminate)

    #il server deve essere già pronto
    if health(ctx) != 200:
        raise SystemExit(
            "Il server non è pronto. Avvialo con: python -m sketchbook server start "
            "(oppure nella finestra tmux 'server')"
        )

    selected = [TESTS[name] for name in tests]
    state = RunState(ctx)
    state.save()

    logger.info(f"Modello: {ctx.model_label} ({ctx.active_model}) | modalità: {ctx.experiment['run_mode']} | test: {tests}")
    logger.info(
        "Campionamento: "
        f"temperature={ctx.experiment['temperature']} top_p={ctx.experiment['top_p']} "
        f"top_k={ctx.experiment.get('top_k')} seed={ctx.experiment['seed']} | "
        f"max_output_tokens={ctx.experiment['max_output_tokens']} | workers={ctx.experiment.get('workers', 1)}"
    )

    notify(ctx, f"VLM run avviato: {ctx.active_model}", f"Test {tests}, modalita {ctx.experiment['run_mode']}", logger)

    started = time.time()
    summary = {}

    try:

        for test in selected:

            logger.info("\n" + "=" * 70 + f"\n{test.TEST_NAME}\n" + "=" * 70)

            path, statuses = run_test(
                ctx, test, logger,
                resume=resume,
                retry_invalid=retry_invalid,
                progress=state.progress
            )

            summary[test.TEST_NAME] = statuses
            state.state["tests"][test.TEST_NAME]["finished"] = True
            state.state["tests"][test.TEST_NAME]["statuses"] = statuses
            state.save()

    except (KeyboardInterrupt, Interrupted) as error:

        state.state["error"] = f"interrotto: {error}"
        state.save()

        logger.warning("Run interrotto. Riprendi con: python -m sketchbook run --resume")
        notify(ctx, f"VLM run INTERROTTO: {ctx.active_model}", "Riprendi con --resume", logger)

        raise SystemExit(130)

    except Exception as error:

        state.state["error"] = f"{type(error).__name__}: {error}"
        state.save()

        logger.error(traceback.format_exc())
        notify(ctx, f"VLM run FALLITO: {ctx.active_model}", state.state["error"][:500], logger)

        raise SystemExit(1)

    state.state["finished"] = True
    state.save()

    minutes = round((time.time() - started) / 60, 1)

    lines = [f"{name}: {statuses}" for name, statuses in summary.items()]

    logger.info(f"\nRun completato in {minutes} minuti.\n" + "\n".join(lines))
    notify(ctx, f"VLM run completato: {ctx.active_model}", f"{minutes} minuti\n" + "\n".join(lines), logger)
