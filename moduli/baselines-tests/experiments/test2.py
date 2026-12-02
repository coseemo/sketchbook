#SECONDO TEST - applicazione della regola
#il modello riceve una singola immagine e una regola già nota
#e deve rispondere YES se l'immagine soddisfa la regola, NO altrimenti
import json
import random
import re
from pathlib import Path

import pandas as pd

from ..common import image_to_data_url, relative_to_root
from .client import sampling_params
from .data import load_kandy_test_data, load_manifests, parse_image_list

TEST_NAME = "test_2_rule_application"
FILE_PREFIX = "test_2_rule_application"

#configurazione del campione
TEST2_IMAGES_PER_DATASET = 25
TEST2_PAIRED_PROBLEMS = 12


#prompt di sistema
system_prompt_test2 = """
    You are an expert in visual concept recognition and Bongard problems.

    You will receive one image and one RULE. The RULE describes a visual
    property or relation, for example a number of objects, the presence
    or absence of a shape or color, a position, an arrangement or a
    relation between objects.

    Decide whether the image satisfies the RULE.

    - Apply the RULE literally and exactly as written: colors, shapes,
      counts, positions and relations must all match.
    - If the RULE states an absence (for example "no triangle",
      "absence of ...", "does not contain ..."), the answer is YES only
      when that element is absent from the whole image.
    - If the RULE says "Does not satisfy the following pattern: X", the
      answer is YES only when X clearly does not hold in the image.
    - Judge only what is visible. Do not rely on the overall style of the
      image, on the kind of objects depicted or on external knowledge.
    - YES and NO are equally likely. Do not favor either answer: decide
      from the visible evidence. If the evidence is mixed, choose the
      answer that is more probable.
    - Keep your reasoning short and stop as soon as the answer is clear.

    Your final answer must be exactly one word: YES or NO.
"""


#prompt utente
def user_prompt_test2(task):

    return f"""
Determine whether the attached image satisfies the following rule:

RULE: {task["rule_text"]}

Answer YES if the image satisfies the rule.
Answer NO if the image does not satisfy the rule.

Return only YES or NO.
"""


#estraiamo YES o NO dalla risposta
def parse_membership(raw_response):

    if not raw_response:
        return None

    text = re.sub(
        r"```[a-zA-Z]*|```",
        "",
        str(raw_response)
    ).strip()

    #proviamo prima a interpretare un eventuale JSON
    try:
        data = json.loads(text)

        if isinstance(data, dict):
            value = data.get("membership") or data.get("answer")

            if str(value).strip().lower() in ["yes", "no"]:
                return {
                    "membership": str(value).strip().lower()
                }

    except (json.JSONDecodeError, TypeError):
        pass

    #cerchiamo una risposta YES/NO nel testo
    matches = re.findall(
        r"\b(YES|NO)\b",
        text,
        flags=re.IGNORECASE
    )

    #accettiamo il risultato solo se non ambiguo
    unique_values = set(value.lower() for value in matches)

    if len(unique_values) == 1:
        return {
            "membership": unique_values.pop()
        }

    return None


#definiamo le due regole dei problemi KANDY
def kandy_rules(concept):

    concept = str(concept).strip()

    if not concept:
        raise ValueError("Concetto KANDY vuoto.")

    #siccome kandy ha una regola esplicita solo per il lato sinistro
    #utilizziamo l'assenza della regola come regola del lato destro
    prefixes = [
        ("Presence of ", "Absence of "),
        ("Presence ", "Absence "),
        ("Presenza di ", "Assenza di "),
        ("Presenza ", "Assenza ")
    ]

    for positive_prefix, negative_prefix in prefixes:

        if concept.lower().startswith(positive_prefix.lower()):
            negative_rule = (
                negative_prefix + concept[len(positive_prefix):]
            )
            break

    else:
        #negazione descrittiva per gli altri concetti
        negative_rule = (
            f"Does not satisfy the following pattern: {concept}"
        )

    return {
        "left": concept,
        "right": negative_rule
    }


#prepariamo i problemi KANDY disponibili
def prepara_kandy_problems(kandy_test_data):

    problems = []

    for _, row in kandy_test_data.iterrows():

        problem_id = str(row["problem_id"])
        rules = kandy_rules(row["kandy_concept"])

        images = {
            "left": parse_image_list(row["positive_images"]),
            "right": parse_image_list(row["negative_images"])
        }

        if not images["left"] or not images["right"]:
            continue

        problems.append({
            "problem_id": problem_id,
            "rules": rules,
            "images": images
        })

    return problems


#prepariamo i profili RWR+ disponibili
def prepara_rwr_problems(rwr_test_data):

    problems = []

    for _, row in rwr_test_data.iterrows():

        problem_id = str(row["profile_id"])

        rules = {
            "left": str(row["left_concept"]).strip(),
            "right": str(row["right_concept"]).strip()
        }

        if not rules["left"] or not rules["right"]:
            continue

        images = {
            "left": parse_image_list(row["left_context"]),
            "right": parse_image_list(row["right_context"])
        }

        if not images["left"] or not images["right"]:
            continue

        problems.append({
            "problem_id": problem_id,
            "rules": rules,
            "images": images
        })

    return problems


#SCOPE COMPLETO: tutte le immagini di tutti i problemi, ciascuna con entrambe le regole
#i task_id hanno lo stesso formato del campione da 100: quel campione è un sottoinsieme di questo,
#quindi con --resume le richieste già fatte non vengono ripetute
def prepare_full(ctx, available_problems):

    TEST2_TASKS = []

    for dataset, problems in available_problems.items():

        folder = ctx.kandy_dir if dataset == "KANDY" else ctx.rwr_dir

        for problem in problems:

            for image_side in ["left", "right"]:

                for image_index, relative_path in problem["images"][image_side]:

                    image_path = folder / relative_path

                    if not image_path.is_file():
                        raise FileNotFoundError(
                            f"Immagine {dataset} non trovata: {image_path}"
                        )

                    #ogni immagine viene confrontata con entrambe le regole
                    for rule_side in ["left", "right"]:

                        TEST2_TASKS.append({
                            "task_id": (
                                f"apply::{dataset}::{problem['problem_id']}::"
                                f"{image_side}::{image_index:02d}::{rule_side}"
                            ),
                            "test": "test_2_rule_application",
                            "dataset": dataset,
                            "problem_id": problem["problem_id"],
                            "image_side": image_side,
                            "image_index": image_index,
                            "image_path": image_path,
                            "rule_side": rule_side,
                            "rule_text": problem["rules"][rule_side],
                            "correct_answer": (
                                "YES" if image_side == rule_side else "NO"
                            )
                        })

    #controlli di coerenza
    task_ids = [task["task_id"] for task in TEST2_TASKS]

    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Sono presenti task duplicati.")

    answers = pd.Series([task["correct_answer"] for task in TEST2_TASKS]).value_counts().to_dict()

    if answers.get("YES") != answers.get("NO"):
        raise ValueError(f"Le risposte attese YES/NO non sono bilanciate: {answers}")

    #in pilot usiamo soltanto le prime richieste
    if ctx.experiment["run_mode"] == "pilot":
        TEST2_TASKS = TEST2_TASKS[:2 * int(ctx.experiment["pilot_limit"])]

    return TEST2_TASKS


#PREPARAZIONE DEI TASK DEL SECONDO TEST
def prepare(ctx, verbose=True):

    manifests = load_manifests(ctx)

    #la selezione usa sempre tutti i problemi, così è identica a quella del run completo
    #in pilot si limitano soltanto le richieste alla fine
    kandy_test_data = load_kandy_test_data(ctx, manifests)
    rwr_test_data = manifests["rwr"].copy()

    #scope: sample = il campione da 100 richieste del notebook, full = tutte le immagini
    scope = ctx.experiment.get("test2_scope", "sample")

    if scope not in ("sample", "full"):
        raise ValueError("test2_scope deve essere sample oppure full.")

    #selezione casuale riproducibile
    test2_rng = random.Random(int(ctx.experiment["seed"]))

    #carichiamo i problemi dei due dataset
    available_problems = {
        "KANDY": prepara_kandy_problems(kandy_test_data),
        "RWR+": prepara_rwr_problems(rwr_test_data)
    }

    if scope == "full":
        return prepare_full(ctx, available_problems)

    #selezioniamo 12 problemi con entrambi i lati disponibili
    #e un tredicesimo problema per l'immagine aggiuntiva
    def seleziona_problemi(dataset, problems, extra_side):

        if len(problems) < TEST2_PAIRED_PROBLEMS + 1:
            raise ValueError(
                f"{dataset}: servono almeno "
                f"{TEST2_PAIRED_PROBLEMS + 1} problemi disponibili."
            )

        shuffled = problems.copy()
        test2_rng.shuffle(shuffled)

        paired = shuffled[:TEST2_PAIRED_PROBLEMS]
        remaining = shuffled[TEST2_PAIRED_PROBLEMS:]

        #il problema aggiuntivo deve avere immagini sul lato richiesto
        extra_candidates = [
            problem for problem in remaining
            if problem["images"][extra_side]
        ]

        if not extra_candidates:
            raise ValueError(
                f"{dataset}: nessun problema disponibile "
                f"per l'immagine aggiuntiva sul lato {extra_side}."
            )

        extra_problem = test2_rng.choice(extra_candidates)

        return paired, extra_problem

    #selezione bilanciata:
    #KANDY riceve un'immagine aggiuntiva LEFT
    #RWR+ riceve un'immagine aggiuntiva RIGHT
    selected_problems = {}

    for dataset, problems in available_problems.items():

        extra_side = "left" if dataset == "KANDY" else "right"

        paired, extra = seleziona_problemi(
            dataset,
            problems,
            extra_side
        )

        selected_problems[dataset] = {
            "paired": paired,
            "extra": extra,
            "extra_side": extra_side
        }

    #aggiungiamo le singole prove
    IMAGE_TASKS = []

    def aggiungi_immagine(dataset, problem, image_side, image_item):

        image_index, relative_path = image_item

        folder = ctx.kandy_dir if dataset == "KANDY" else ctx.rwr_dir
        image_path = folder / relative_path

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Immagine {dataset} non trovata: {image_path}"
            )

        #ogni immagine viene confrontata con entrambe le regole
        for rule_side in ["left", "right"]:

            IMAGE_TASKS.append({
                "task_id": (
                    f"apply::{dataset}::{problem['problem_id']}::"
                    f"{image_side}::{image_index:02d}::{rule_side}"
                ),
                "test": "test_2_rule_application",
                "dataset": dataset,
                "problem_id": problem["problem_id"],
                "image_side": image_side,
                "image_index": image_index,
                "image_path": image_path,
                "rule_side": rule_side,
                "rule_text": problem["rules"][rule_side],

                "correct_answer": (
                    "YES" if image_side == rule_side else "NO"
                )
            })

    #creiamo le prove per i due dataset
    for dataset, selection in selected_problems.items():

        #12 problemi: un'immagine per ciascun lato
        for problem in selection["paired"]:

            for image_side in ["left", "right"]:

                selected_image = test2_rng.choice(
                    problem["images"][image_side]
                )

                aggiungi_immagine(
                    dataset,
                    problem,
                    image_side,
                    selected_image
                )

        #un tredicesimo problema: una sola immagine
        extra_problem = selection["extra"]
        extra_side = selection["extra_side"]

        selected_image = test2_rng.choice(
            extra_problem["images"][extra_side]
        )

        aggiungi_immagine(
            dataset,
            extra_problem,
            extra_side,
            selected_image
        )

    #creiamo il dataframe delle prove
    test2_tasks_df = pd.DataFrame(IMAGE_TASKS)

    TEST2_TASKS = test2_tasks_df.to_dict("records")

    #controlli di coerenza
    if len(TEST2_TASKS) != 100:
        raise ValueError(
            f"Attese 100 richieste, trovate {len(TEST2_TASKS)}."
        )

    if test2_tasks_df["task_id"].duplicated().any():
        raise ValueError("Sono presenti task duplicati.")

    if not test2_tasks_df["image_path"].apply(
        lambda path: Path(path).is_file()
    ).all():
        raise FileNotFoundError("Una o più immagini non sono disponibili.")

    if test2_tasks_df["correct_answer"].value_counts().to_dict() != {
        "YES": 50,
        "NO": 50
    }:
        raise ValueError("Le risposte attese YES/NO non sono bilanciate.")

    #in pilot usiamo soltanto le prime richieste
    if ctx.experiment["run_mode"] == "pilot":
        TEST2_TASKS = TEST2_TASKS[:2 * int(ctx.experiment["pilot_limit"])]

    return TEST2_TASKS


def task_key(item):
    return str(item["task_id"])


def task_label(task):
    return f"{task['dataset']} - {task['problem_id']} | immagine {task['image_side']} | regola {task['rule_side']}"


def new_record(ctx, task, model_name):

    #percorso relativo al progetto, quando possibile
    relative_image_path = relative_to_root(Path(task["image_path"]), ctx.root)

    return {
        "test": "test_2_rule_application",
        "task_id": task["task_id"],
        "model": ctx.active_model,
        "model_label": ctx.model_label,
        "server_model_name": model_name,

        "dataset": task["dataset"],
        "problem_id": task["problem_id"],

        "image_path": relative_image_path,
        "input_images": [relative_image_path],

        "image_side": task["image_side"],
        "image_index": task["image_index"],

        "rule_side": task["rule_side"],
        "rule_text": task["rule_text"],

        #riferimento utilizzato solo nella valutazione
        "correct_answer": task["correct_answer"],
        "reference": {
            "image_side": task["image_side"],
            "rule_side": task["rule_side"],
            "rule_text": task["rule_text"],
            "correct_answer": task["correct_answer"]
        },

        "thinking_enabled": ctx.experiment["thinking_enabled"],
        "reasoning_budget": ctx.server["reasoning_budget"],
        "max_output_tokens": ctx.experiment["max_output_tokens"],
        "temperature": ctx.experiment["temperature"],
        "top_p": ctx.experiment["top_p"],
        "seed": ctx.experiment["seed"],

        "prompt_version": "test2_v1_single_rule_yes_no",
        "test2_scope": ctx.experiment.get("test2_scope", "sample"),

        "raw_response": None,
        "reasoning_response": None,
        "parsed_response": None,
        "predicted_answer": None,
        "is_correct": None,

        "status": "pending",
        "finish_reason": None,
        "usage": None,
        "timings": None,
        "elapsed_seconds": None,

        "semantic_review": "pending"
    }


def build_payload(ctx, task, model_name):

    #convertiamo l'immagine in base64
    image_data_url = image_to_data_url(Path(task["image_path"]))

    #prepariamo la richiesta multimodale
    payload = {
        "model": model_name,

        "messages": [
            {
                "role": "system",
                "content": system_prompt_test2
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_data_url
                        }
                    },
                    {
                        "type": "text",
                        "text": user_prompt_test2(task)
                    }
                ]
            }
        ]
    }

    payload.update(sampling_params(ctx, ctx.experiment["max_output_tokens"]))

    return payload


#analizziamo la risposta
def interpret(record, task, raw_response, reasoning_response, finish_reason):

    if not raw_response.strip():

        if reasoning_response:
            record["status"] = "reasoning_without_final"
        else:
            record["status"] = "empty_output"

    else:

        parsed_response = parse_membership(raw_response)

        if parsed_response is None:

            if finish_reason == "length":
                record["status"] = "truncated_output"
            else:
                record["status"] = "invalid_output_format"

        else:

            predicted_answer = parsed_response["membership"]

            record["parsed_response"] = parsed_response
            record["predicted_answer"] = predicted_answer.upper()

            record["is_correct"] = (
                predicted_answer.upper() == task["correct_answer"]
            )

            record["status"] = "valid_output"
