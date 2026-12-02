#piccolo test preliminare per verificare che il server funzioni
#python -m sketchbook smoke
import json
import time

import pandas as pd
import requests
from PIL import Image, ImageDraw

from .common import Context, image_to_data_url, setup_logging
from .server import health, server_model_name


#chiamata base al server
def chat(ctx, messages, max_tokens):

    payload = {
        "model": ctx.model_label,
        "messages": messages,
        "temperature": float(ctx.experiment["temperature"]),
        "top_p": float(ctx.experiment["top_p"]),
        "seed": int(ctx.experiment["seed"]),
        "max_tokens": int(max_tokens),
        "stream": False
    }

    for key in ["top_k", "min_p", "presence_penalty"]:
        if ctx.experiment.get(key) is not None:
            payload[key] = ctx.experiment[key]

    start_time = time.perf_counter()

    try:
        response = requests.post(
            f"{ctx.base_url}/chat/completions",
            json=payload,
            headers=ctx.headers(),
            timeout=int(ctx.server["request_timeout"])
        )

    except requests.exceptions.Timeout:
        raise RuntimeError("Timeout durante l'elaborazione.")

    except requests.exceptions.ConnectionError:
        raise RuntimeError("Connessione al server interrotta.")

    elapsed_time = time.perf_counter() - start_time

    #controlliamo la risposta
    if response.status_code != 200:
        print("Errore HTTP:", response.status_code)
        print("Risposta del server:", response.text)
        raise RuntimeError("Richiesta non completata.")

    result = response.json()
    choices = result.get("choices", [])

    if not choices:
        raise RuntimeError(f"Nessuna risposta generata: {result}")

    return result, choices[0], elapsed_time


def describe_speed(result):

    timings = result.get("timings") or {}

    prompt_speed = timings.get("prompt_per_second")
    generation_speed = timings.get("predicted_per_second")

    if prompt_speed and generation_speed:
        return f"prefill {prompt_speed:.1f} token/s | generazione {generation_speed:.1f} token/s"

    return "velocità non disponibile"


#immagine sintetica: serve a provare la visione anche senza dataset
def make_test_image(path):

    image = Image.new("RGB", (448, 448), "white")
    draw = ImageDraw.Draw(image)

    draw.rectangle([40, 120, 200, 280], fill=(220, 30, 30))
    draw.ellipse([250, 120, 410, 280], fill=(30, 60, 220))

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)

    return path


#sceglie un'immagine del dataset se esiste, altrimenti usa quella sintetica
def pick_image(ctx):

    manifest_path = ctx.kandy_dir / ctx.config["datasets"]["kandy"]["manifest"]

    if manifest_path.is_file():

        #selezioniamo una singola immagine dal dataset
        sample_row = pd.read_csv(manifest_path).iloc[0]
        sample_images = json.loads(sample_row["positive_images"])
        sample_image_path = ctx.kandy_dir / sample_images[0]

        if sample_image_path.is_file():
            return sample_image_path, f"KANDY {sample_row['problem_id']}", False

    synthetic = make_test_image(ctx.logs_dir / "smoke_test_image.png")

    return synthetic, "immagine sintetica (quadrato rosso e cerchio blu)", True


def run(model=None):

    ctx = Context(model=model)
    ctx.make_dirs()
    logger = setup_logging("smoke", ctx.logs_dir)

    logger.info(f"Modello selezionato: {ctx.active_model} ({ctx.model_label})")

    #1. il server risponde?
    code = health(ctx)

    if code != 200:
        raise SystemExit(
            f"Server non pronto (stato {code}). Avvialo con: python -m sketchbook server start"
        )

    logger.info(f"[1/3] Server pronto - modello caricato: {server_model_name(ctx)}")

    #2. test di solo testo
    result, choice, elapsed = chat(
        ctx,
        [{"role": "user", "content": "Rispondi solo con la parola: pronto"}],
        max_tokens=int(ctx.server["reasoning_budget"]) + 256
    )

    text = choice["message"].get("content") or ""
    reasoning = choice["message"].get("reasoning_content") or ""

    logger.info(f"[2/3] Test testuale: {text.strip()[:80]!r} | reasoning: {len(reasoning)} caratteri | {round(elapsed, 2)}s")
    logger.info(f"      {describe_speed(result)}")

    if not text.strip():
        raise SystemExit("Il modello non ha restituito testo (finish_reason: " + str(choice.get("finish_reason")) + ").")

    #3. test con immagine
    image_path, source, synthetic = pick_image(ctx)
    logger.info(f"[3/3] Test visione su: {source}")

    result, choice, elapsed = chat(
        ctx,
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Osserva attentamente l'immagine. "
                            "Descrivi brevemente in italiano le forme "
                            "geometriche e i colori che riesci a riconoscere. "
                            "Non inventare elementi non visibili."
                        )
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": image_to_data_url(image_path)}
                    }
                ]
            }
        ],
        max_tokens=int(ctx.server["reasoning_budget"]) + 1024
    )

    description = choice["message"].get("content") or ""

    #mostriamo i risultati
    logger.info(f"Tempo di risposta: {round(elapsed, 2)} secondi")
    logger.info(f"Fine generazione: {choice.get('finish_reason')}")
    logger.info(f"Token utilizzati: {result.get('usage')}")
    logger.info(f"      {describe_speed(result)}")

    if not description.strip():
        raise SystemExit("Il modello non ha restituito testo per l'immagine: il proiettore mmproj potrebbe non funzionare.")

    logger.info("\nDescrizione del modello:\n" + description)

    #con l'immagine sintetica sappiamo cosa aspettarci
    if synthetic:

        lowered = description.lower()
        sees_red = any(word in lowered for word in ["rosso", "rossa", "red"])
        sees_blue = any(word in lowered for word in ["blu", "azzurr", "blue"])

        if sees_red and sees_blue:
            logger.info("\nOK: il modello vede correttamente i colori.")
        else:
            logger.warning(
                "\nATTENZIONE: nella descrizione non compaiono rosso e blu. "
                "Controlla il file mmproj e i log del server."
            )

    logger.info("\nSmoke test completato.")
