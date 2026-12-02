#parte comune dei quattro test: richiesta al server, gestione degli errori, salvataggio e ripresa
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Lock

import requests

from ..common import read_jsonl


#stati per cui il modello ha comunque risposto: in caso di ripresa non vengono rifatti
ANSWERED_STATUSES = {
    "valid_output",
    "invalid_output_format",
    "truncated_output",
    "incomplete_output",
    "reasoning_without_final",
    "empty_output"
}


#parametri di campionamento letti dal file yaml
#top_k, min_p e presence_penalty vengono inviati solo se impostati
def sampling_params(ctx, max_tokens):

    experiment = ctx.experiment

    params = {
        "temperature": float(experiment["temperature"]),
        "top_p": float(experiment["top_p"]),
        "seed": int(experiment["seed"]),
        "max_tokens": int(max_tokens),
        "stream": False
    }

    for key in ["top_k", "min_p", "presence_penalty"]:

        if experiment.get(key) is not None:
            params[key] = float(experiment[key]) if key != "top_k" else int(experiment[key])

    return params


#gestisce il file dei risultati: ogni risposta viene scritta subito
#e, con la ripresa, si riparte dal file dell'ultimo run senza rifare quello già fatto
class ResultWriter:

    def __init__(self, ctx, file_prefix, key_fn, resume=False, retry_invalid=False):

        self.lock = Lock()
        self.key_fn = key_fn
        self.done = set()
        self.path = None

        folder = ctx.model_results_dir
        folder.mkdir(parents=True, exist_ok=True)

        if resume:

            candidates = sorted(
                [path for path in folder.glob(f"{file_prefix}*.jsonl")],
                key=lambda path: path.stat().st_mtime,
                reverse=True
            )

            if candidates:

                self.path = candidates[0]
                records = read_jsonl(self.path)

                kept = []

                for record in records:

                    status = record.get("status")
                    answered = status in ANSWERED_STATUSES

                    #di solito si rifanno solo gli errori di rete o di esecuzione
                    #con retry_invalid anche le risposte non valide
                    if answered and (status == "valid_output" or not retry_invalid):
                        kept.append(record)

                #riscriviamo il file senza i record da rifare, per non avere duplicati
                with open(self.path, "w", encoding="utf-8") as file:
                    for record in kept:
                        file.write(json.dumps(record, ensure_ascii=False) + "\n")

                self.done = {key_fn(record) for record in kept}

        if self.path is None:

            run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.path = folder / f"{file_prefix}_{run_timestamp}.jsonl"

    def is_done(self, key):
        return key in self.done

    def write(self, record):

        with self.lock:
            with open(self.path, "a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")


#esegue la richiesta e riempie il record con la risposta
#gli stati di errore sono gli stessi usati nei notebook
def execute(ctx, record, payload_fn, interpret_fn, task):

    start_time = time.perf_counter()
    response = None

    try:

        #prepariamo la richiesta al modello
        payload = payload_fn()

        #registriamo il campionamento usato
        record["sampling"] = {
            key: payload[key]
            for key in ["temperature", "top_p", "top_k", "min_p", "presence_penalty", "seed"]
            if key in payload
        }

        #inviamo la richiesta al modello
        response = requests.post(
            f"{ctx.base_url}/chat/completions",
            json=payload,
            headers=ctx.headers(),
            timeout=int(ctx.server["request_timeout"])
        )

        response.raise_for_status()

        result = response.json()
        choices = result.get("choices", [])

        if not choices:
            raise ValueError("Il server non ha restituito risposte.")

        message = choices[0].get("message", {})

        raw_response = message.get("content") or ""
        reasoning_response = message.get("reasoning_content") or ""

        #registriamo la risposta originale
        record["raw_response"] = raw_response
        record["reasoning_response"] = reasoning_response
        record["finish_reason"] = choices[0].get("finish_reason")
        record["usage"] = result.get("usage")
        record["timings"] = result.get("timings")

        #controlliamo il formato della risposta
        interpret_fn(record, task, raw_response, reasoning_response, record["finish_reason"])

    except requests.exceptions.Timeout:

        record["status"] = "timeout_error"

    except requests.exceptions.HTTPError as error:

        record["status"] = "http_error"
        record["error"] = (
            response.text[:3000] if response is not None
            else str(error)
        )

    except requests.exceptions.RequestException as error:

        record["status"] = "request_error"
        record["error"] = str(error)

    except Exception as error:

        record["status"] = "execution_error"
        record["error"] = str(error)

    finally:

        record["elapsed_seconds"] = round(
            time.perf_counter() - start_time, 2
        )

    return record


#esegue tutti i task di un test
#test è uno dei moduli test1 ... test4, che definiscono prompt, task e interpretazione della risposta
def run_test(ctx, test, logger, resume=False, retry_invalid=False, progress=None):

    from ..server import server_model_name

    tasks = test.prepare(ctx)

    if not tasks:
        raise ValueError(f"Non ci sono task da eseguire in {test.TEST_NAME}.")

    #recuperiamo il modello caricato nel server
    model_name = server_model_name(ctx)

    writer = ResultWriter(
        ctx,
        test.FILE_PREFIX,
        test.task_key,
        resume=resume,
        retry_invalid=retry_invalid
    )

    pending = [task for task in tasks if not writer.is_done(test.task_key(task))]

    logger.info(f"{test.TEST_NAME}: {len(tasks)} task totali, {len(tasks) - len(pending)} già fatti, {len(pending)} da eseguire")
    logger.info(f"Modello caricato nel server: {model_name}")
    logger.info(f"Risultati in: {writer.path}")

    counters = {"done": len(tasks) - len(pending)}
    lock = Lock()

    if progress:
        progress(test.TEST_NAME, counters["done"], len(tasks), writer.path)

    def work(task):

        record = test.new_record(ctx, task, model_name)

        execute(
            ctx,
            record,
            lambda: test.build_payload(ctx, task, model_name),
            test.interpret,
            task
        )

        #salviamo immediatamente ogni risultato
        writer.write(record)

        with lock:
            counters["done"] += 1
            position = counters["done"]

        logger.info(
            f"[{position}/{len(tasks)}] {test.task_label(task)} | "
            f"stato={record['status']} | {record['finish_reason']} | {record['elapsed_seconds']}s"
        )

        if record["status"] != "valid_output":
            logger.info(f"    anteprima risposta: {str(record.get('raw_response') or record.get('error') or '')[:200]!r}")

        if progress:
            progress(test.TEST_NAME, position, len(tasks), writer.path)

        return record

    workers = max(1, int(ctx.experiment.get("workers", 1)))

    if workers == 1:
        records = [work(task) for task in pending]

    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(work, pending))

    #riepilogo del run
    statuses = {}

    for record in records:
        statuses[record["status"]] = statuses.get(record["status"], 0) + 1

    logger.info(f"{test.TEST_NAME} terminato. Stati: {statuses}")
    logger.info(f"Risultati salvati in: {writer.path}")

    return writer.path, statuses
