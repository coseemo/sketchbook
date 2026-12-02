#QUARTO TEST - contesto KANDY, target RWR+
#a ogni richiesta vengono presentate due immagini composte da esempi dei gruppi LEFT e RIGHT
#di una matrice Bongard di KANDY e una terza immagine di RWR+ da classificare
import json
import re
from math import ceil
from pathlib import Path

import pandas as pd
from PIL import Image

from ..common import image_to_data_url, relative_to_root
from .client import sampling_params

TEST_NAME = "test_4_context_generalization"
FILE_PREFIX = "test_4_context_generalization"


#prompt di sistema
system_prompt_test4 = """
You are an expert in visual concept recognition and Bongard problems.

You will receive three images:
1. A contact sheet with examples of the LEFT group.
2. A contact sheet with examples of the RIGHT group.
3. A single target image to classify.

Each contact sheet is a grid of example tiles on a white background:
ignore the white margins, every tile is one example.
The examples come from the KANDY dataset (synthetic geometric images).
The target comes from a different dataset (it may be a photograph).

Every LEFT example satisfies one hidden concept and no RIGHT example
does. The RIGHT group is often defined by the opposite of that concept
or by its absence.

How to work:
1. Find the abstract property or relation that is constant within the
   LEFT sheet and absent from the RIGHT sheet: number of objects,
   presence or absence of a shape or color, size, position, order,
   arrangement, symmetry, same or different, combined structures.
2. Restate that property in terms that do not depend on the dataset.
   For example "contains no triangle" or "two objects of the same
   color" can be checked on a photograph as well.
3. Examine the target. Does it have the LEFT property, or the RIGHT
   property (often the opposite or the absence)? Check both.
4. Do not decide from the visual style, from the subject of the image
   or from its resemblance to one of the sheets. The target is equally
   likely to belong to either group: do not default to one side.
5. You must always choose one group, the one that fits the concept
   better, even if the match is imperfect. Do not invent visual
   properties that cannot be observed and do not use external knowledge.
6. Keep your reasoning focused and stop as soon as the decision is clear.

You must make exactly ONE classification.

The classification field must contain exactly one of these values:
LEFT
RIGHT

The text "LEFT or RIGHT" is NOT a valid classification.
Never reproduce both alternatives in the answer.

Your answer must follow exactly this format:

CLASSIFICATION: [ONE CHOICE]
EXPLANATION: [One or two concise sentences, maximum 35 words.]

In the explanation, name the property you found and say which
visible feature of the target supports your classification.

Do not include any additional text.
"""


#prompt utente
user_prompt_test4 = """
The first attached image contains examples from the LEFT group.
The second attached image contains examples from the RIGHT group.
The third attached image is the target.

Determine which group the target belongs to.

Find the property that separates the two groups, express it
independently of the dataset, and check whether the target has it.
Do not choose by visual style or subject.

You MUST choose exactly one group.

Return exactly two fields:

CLASSIFICATION: LEFT

or

CLASSIFICATION: RIGHT

Choose only one of these classifications.
Do not write "LEFT or RIGHT" in the classification field.

EXPLANATION: Name the property and the visible feature of the target
that supports your choice.

Do not provide additional text.
"""


#estraiamo classificazione e spiegazione
def parse_test4_response(raw_response):

    text = re.sub(
        r"```[a-zA-Z]*|```",
        "",
        str(raw_response or "")
    ).strip()

    if not text:
        return None

    #rimuoviamo eventuale formattazione markdown
    text = text.replace("**", "").replace("__", "")

    #proviamo prima a interpretare un eventuale json
    try:

        data = json.loads(text)

        if isinstance(data, dict):

            classification = (
                data.get("classification")
                or data.get("prediction")
                or data.get("answer")
            )

            classification = str(
                classification or ""
            ).strip().lower()

            explanation = (
                data.get("explanation")
                or data.get("rationale")
                or data.get("justification")
                or ""
            )

            if classification in ["left", "right"]:

                return {
                    "classification": classification,
                    "explanation": str(explanation).strip()
                }

    except (json.JSONDecodeError, TypeError):
        pass

    #cerchiamo una classificazione esplicita su una riga
    classification_match = re.search(
        r"^\s*(?:CLASSIFICATION|ANSWER)\s*:\s*(LEFT|RIGHT)\s*[.!]?\s*$",
        text,
        flags=re.IGNORECASE | re.MULTILINE
    )

    #fallback per risposte composte da LEFT o RIGHT nella prima riga
    if classification_match is None:

        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        if lines and lines[0].upper() in ["LEFT", "RIGHT"]:

            classification = lines[0].lower()

        else:

            return None

    else:

        classification = classification_match.group(1).lower()

    #estraiamo separatamente la spiegazione
    explanation_match = re.search(
        r"^\s*EXPLANATION\s*:\s*(.*?)(?=\n\s*(?:CLASSIFICATION|ANSWER)\s*:|\Z)",
        text,
        flags=re.IGNORECASE | re.MULTILINE | re.DOTALL
    )

    explanation = (
        explanation_match.group(1).strip()
        if explanation_match else ""
    )

    return {
        "classification": classification,
        "explanation": explanation
    }


#creiamo un foglio visivo con le immagini di un lato
def crea_foglio_contesto(image_paths, output_path):

    if not image_paths:
        raise ValueError("Il foglio di contesto non può essere vuoto.")

    tile_width = 280
    tile_height = 280
    columns = 3
    rows = ceil(len(image_paths) / columns)
    margin = 14

    sheet_width = (
        columns * tile_width +
        (columns + 1) * margin
    )

    sheet_height = (
        rows * tile_height +
        (rows + 1) * margin
    )

    sheet = Image.new(
        "RGB",
        (sheet_width, sheet_height),
        "white"
    )

    resampling = getattr(Image, "Resampling", Image).LANCZOS

    for index, image_path in enumerate(image_paths):

        with Image.open(image_path) as image:
            tile = image.convert("RGB")

        tile.thumbnail(
            (tile_width, tile_height),
            resampling
        )

        column = index % columns
        row = index // columns

        x = (
            margin +
            column * (tile_width + margin) +
            (tile_width - tile.width) // 2
        )

        y = (
            margin +
            row * (tile_height + margin) +
            (tile_height - tile.height) // 2
        )

        sheet.paste(tile, (x, y))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)

    return output_path


#PREPARAZIONE DEI TASK DEL QUARTO TEST
def prepare(ctx):

    cross_test_manifest_path = (
        ctx.overlap_dir / ctx.config["datasets"]["overlap"]["cross_test_manifest"]
    )

    if not Path(cross_test_manifest_path).is_file():
        raise FileNotFoundError(
            f"Manifest cross-dataset non trovato: {cross_test_manifest_path}"
        )

    test4_manifest = pd.read_csv(cross_test_manifest_path)

    required_test4_columns = {
        "problem_id",
        "target_image",
        "target_gold_side",
        "left_context_kandy",
        "right_context_kandy"
    }

    missing_columns = required_test4_columns - set(test4_manifest.columns)

    if missing_columns:
        raise ValueError(
            f"Colonne mancanti nel manifest Test 4: {missing_columns}"
        )

    if test4_manifest.empty:
        raise ValueError("Il manifest cross-dataset è vuoto.")

    #risolviamo i percorsi relativi a OVERLAP_DIR
    def resolve_overlap_image(image_ref):

        path = Path(str(image_ref))

        if not path.is_absolute():
            path = Path(ctx.overlap_dir) / path

        path = path.resolve()

        if not path.is_file():
            raise FileNotFoundError(
                f"Immagine cross-dataset non trovata: {path}"
            )

        return path

    #leggiamo le liste di immagini dal manifest
    def parse_manifest_image_list(value):

        if isinstance(value, list):
            return [str(path) for path in value]

        if pd.isna(value):
            return []

        paths = json.loads(str(value))

        if not isinstance(paths, list):
            raise ValueError("Una lista di immagini del manifest non è valida.")

        return [str(path) for path in paths]

    #cartella condivisa degli input visivi
    TEST4_INPUTS_DIR = (
        Path(ctx.experiments_dir) / "test4_shared_inputs"
    )

    TEST4_INPUTS_DIR.mkdir(parents=True, exist_ok=True)

    #prepariamo gli episodi
    TEST4_TASKS = []
    sheet_cache = {}

    for _, row in test4_manifest.iterrows():

        problem_id = str(row["problem_id"])
        gold_side = str(row["target_gold_side"]).strip().lower()

        if gold_side not in ["left", "right"]:
            raise ValueError(
                f"Lato gold non valido per {problem_id}: {gold_side}"
            )

        left_refs = parse_manifest_image_list(
            row["left_context_kandy"]
        )

        right_refs = parse_manifest_image_list(
            row["right_context_kandy"]
        )

        if not left_refs or not right_refs:
            raise ValueError(
                f"Contesto vuoto per il problema {problem_id}"
            )

        left_paths = [
            resolve_overlap_image(path)
            for path in left_refs
        ]

        right_paths = [
            resolve_overlap_image(path)
            for path in right_refs
        ]

        target_path = resolve_overlap_image(
            row["target_image"]
        )

        #il contesto è uguale per i due target dello stesso problema
        if problem_id not in sheet_cache:

            safe_problem_id = re.sub(
                r"[^A-Za-z0-9_.-]+",
                "_",
                problem_id
            )

            problem_input_dir = (
                TEST4_INPUTS_DIR / safe_problem_id
            )

            left_sheet = crea_foglio_contesto(
                left_paths,
                problem_input_dir / "context_left.png"
            )

            right_sheet = crea_foglio_contesto(
                right_paths,
                problem_input_dir / "context_right.png"
            )

            sheet_cache[problem_id] = {
                "left_sheet": left_sheet,
                "right_sheet": right_sheet
            }

        sheets = sheet_cache[problem_id]

        TEST4_TASKS.append({

            "task_id": f"cross::{problem_id}::{gold_side}",

            "dataset": "Cross-dataset",
            "problem_id": problem_id,

            "left_context_paths": left_paths,
            "right_context_paths": right_paths,

            "left_sheet_path": sheets["left_sheet"],
            "right_sheet_path": sheets["right_sheet"],

            "target_path": target_path,
            "correct_side": gold_side,

            "kandy_count_left": len(left_paths),
            "kandy_count_right": len(right_paths)
        })

    if not TEST4_TASKS:
        raise ValueError("Nessun episodio disponibile per il Test 4.")

    #controlliamo che ogni problema abbia entrambi i target
    test4_gold_sides = (
        pd.DataFrame(TEST4_TASKS)
        .groupby("problem_id")["correct_side"]
        .apply(set)
    )

    incomplete_problems = [
        problem_id
        for problem_id, sides in test4_gold_sides.items()
        if sides != {"left", "right"}
    ]

    if incomplete_problems:
        raise ValueError(
            "Alcuni problemi non hanno entrambi i target: "
            f"{incomplete_problems}"
        )

    #in pilot usiamo soltanto i primi episodi
    if ctx.experiment["run_mode"] == "pilot":
        TEST4_TASKS = TEST4_TASKS[:int(ctx.experiment["pilot_limit"])]

    return TEST4_TASKS


def task_key(item):
    return str(item["task_id"])


def task_label(task):
    return f"{task['problem_id']} - target {task['correct_side']}"


def new_record(ctx, task, model_name):

    left_sheet = Path(task["left_sheet_path"])
    right_sheet = Path(task["right_sheet_path"])
    target_path = Path(task["target_path"])

    input_paths = [
        left_sheet,
        right_sheet,
        target_path
    ]

    input_paths_relative = [
        relative_to_root(path, ctx.root)
        for path in input_paths
    ]

    target_path_relative = relative_to_root(target_path, ctx.root)

    return {

        "test": "test_4_context_generalization",
        "task_id": task["task_id"],

        "model": ctx.active_model,
        "model_label": ctx.model_label,
        "server_model_name": model_name,

        "dataset": "Cross-dataset",
        "problem_id": task["problem_id"],

        "experiment": "KANDY context -> RWR+ target",

        #ordine richiesto dal revisore universale
        "input_images": input_paths_relative,
        "target_path": target_path_relative,

        "kandy_count_left": task["kandy_count_left"],
        "kandy_count_right": task["kandy_count_right"],
        "rwr_count_left": 0,
        "rwr_count_right": 0,

        #riferimento conservato solo per valutazione
        "correct_side": task["correct_side"],

        "reference": {
            "context_source": "KANDY",
            "target_source": "RWR+",
            "correct_side": task["correct_side"]
        },

        "thinking_enabled": ctx.experiment["thinking_enabled"],
        "reasoning_budget": ctx.server["reasoning_budget"],
        "max_output_tokens": ctx.experiment["max_output_tokens"],

        "prompt_version": "test4_v3_cross_dataset_transfer_focus",

        "raw_response": None,
        "reasoning_response": None,

        "parsed_response": None,
        "predicted_side": None,
        "explanation": None,

        "is_correct": None,

        "status": "pending",
        "finish_reason": None,
        "usage": None,
        "timings": None,
        "elapsed_seconds": None
    }


def build_payload(ctx, task, model_name):

    input_paths = [
        Path(task["left_sheet_path"]),
        Path(task["right_sheet_path"]),
        Path(task["target_path"])
    ]

    #prepariamo le tre immagini nell'ordine definito
    image_content = []

    for image_path in input_paths:

        image_content.append({
            "type": "image_url",
            "image_url": {
                "url": image_to_data_url(image_path)
            }
        })

    image_content.append({
        "type": "text",
        "text": user_prompt_test4
    })

    payload = {

        "model": model_name,

        "messages": [
            {
                "role": "system",
                "content": system_prompt_test4
            },
            {
                "role": "user",
                "content": image_content
            }
        ]
    }

    payload.update(sampling_params(ctx, ctx.experiment["max_output_tokens"]))

    return payload


#estraiamo classificazione e spiegazione
def interpret(record, task, raw_response, reasoning_response, finish_reason):

    parsed_response = parse_test4_response(raw_response)

    if parsed_response is not None:

        predicted_side = parsed_response["classification"]
        explanation = parsed_response["explanation"]

        record["parsed_response"] = parsed_response
        record["predicted_side"] = predicted_side
        record["explanation"] = explanation

        record["is_correct"] = (
            predicted_side == task["correct_side"]
        )

        record["status"] = "valid_output"

    elif reasoning_response and not raw_response.strip():

        record["status"] = "reasoning_without_final"

    elif not raw_response.strip():

        record["status"] = "empty_output"

    else:

        record["status"] = "invalid_output_format"
