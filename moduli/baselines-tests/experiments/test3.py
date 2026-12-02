#TERZO TEST - generazione di 20 ipotesi
#vengono sottoposte al modello le matrici bongard di riferimento e gli si richiede
#di formulare 20 ipotesi di regole che separano correttamente i due lati della matrice
import json
import re
from pathlib import Path

from ..common import image_to_data_url, relative_to_root
from .client import sampling_params
from . import test1

TEST_NAME = "test_3_generation_20"
FILE_PREFIX = "test_3_generation_20"


#andiamo a forzare lo schema della risposta
#per ottenere esattamente 20 ipotesi
TEST3_RESPONSE_SCHEMA = {

    "type": "object",

    "properties": {

        "hypotheses": {

            "type": "array",

            #numero di ipotesi obbligatorio
            "minItems": 20,
            "maxItems": 20,

            "items": {

                "type": "object",

                "properties": {

                    "left_rule": {
                        "type": "string",
                        "minLength": 1
                    },

                    "right_rule": {
                        "type": "string",
                        "minLength": 1
                    }
                },

                "required": [
                    "left_rule",
                    "right_rule"
                ],

                "additionalProperties": False
            }
        }
    },

    "required": [
        "hypotheses"
    ],

    "additionalProperties": False
}


system_prompt_test3 = """
    You are an expert in visual concept learning and Bongard problems.

    A Bongard problem consists of two groups of images, LEFT and RIGHT.
    Every image of the LEFT group satisfies one hidden concept and no
    image of the RIGHT group does. The RIGHT group is often defined by
    the opposite of that concept, or simply by its absence.

    The input is one composite image arranged as a grid of 4 columns
    and 3 rows. Columns 1 and 2 hold the LEFT group, columns 3 and 4
    hold the RIGHT group. Completely blank cells are empty placeholders:
    ignore them.

    The concept is abstract: a property or relation shared by all the
    examples of a group, not what the objects are called.

    Your task is to propose 20 candidate hypotheses about the hidden
    concept, ordered from the most likely to the least likely.

    A hypothesis is a pair of rules: one for the LEFT group and one for
    the RIGHT group. Each rule must be a short, precise property that can
    be checked on a single image (about 8-12 words).

    How to work:
    1. Look at each non-empty example and note what varies: count, shapes,
       colors, sizes, positions, arrangement.
    2. Find the properties that are constant within LEFT and absent from
       RIGHT. The best-supported hypotheses come first.
    3. The 20 hypotheses must be genuinely different from each other. Two
       hypotheses are duplicates if they would sort all the examples in the
       same way, even when worded differently. Vary the kind of property
       being tested: number, shape, color, size, position, order,
       arrangement, symmetry, presence or absence, same or different,
       combined structures. Include hypotheses where the RIGHT rule is the
       absence of the LEFT property.
    4. Do not describe individual images. Do not use external knowledge and
       do not invent details that are not visible.
    5. Check the first few hypotheses against all the examples. Do not
       verify all twenty exhaustively.
"""


user_prompt_test3 = """
Analyze the attached Bongard matrix.

The first two columns represent the LEFT group.
The last two columns represent the RIGHT group.

Generate exactly 20 distinct candidate hypotheses, ordered from the
most likely to the least likely.

Each candidate must contain:
- left_rule: a concise visual rule describing LEFT
- right_rule: a concise visual rule describing RIGHT

Requirements:

1. Generate exactly 20 hypotheses, most likely first.
2. Include both rules in every hypothesis.
3. Use short and precise descriptions.
4. Avoid introductory text and explanations.
5. Hypotheses that would sort the examples in the same way are
   duplicates: replace them with genuinely different interpretations.
6. Do not use information external to the images.

Return only a JSON object with the following structure:

{
  "hypotheses": [
    {
      "left_rule": "Short description of LEFT",
      "right_rule": "Short description of RIGHT"
    }
  ]
}

The hypotheses array must contain exactly 20 objects.
Do not include any other fields or text.
"""


#estraiamo le ipotesi dal JSON
def parse_test3_response(raw_response):

    raw = str(raw_response or "").strip()

    if not raw:
        return None

    #rimuoviamo eventuali blocchi markdown
    clean = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        raw,
        flags=re.IGNORECASE
    ).strip()

    try:
        decoded = json.loads(clean)

    except json.JSONDecodeError:

        #tentiamo il recupero di un oggetto JSON parziale
        start = clean.find("{")

        if start < 0:
            return None

        try:
            decoded, _ = json.JSONDecoder().raw_decode(
                clean[start:]
            )

        except json.JSONDecodeError:
            return None

    if not isinstance(decoded, dict):
        return None

    hypotheses = decoded.get("hypotheses")

    if not isinstance(hypotheses, list):
        return None

    parsed_hypotheses = []

    for hypothesis in hypotheses:

        if not isinstance(hypothesis, dict):
            continue

        left_rule = str(
            hypothesis.get("left_rule", "")
        ).strip()

        right_rule = str(
            hypothesis.get("right_rule", "")
        ).strip()

        if not left_rule or not right_rule:
            continue

        parsed_hypotheses.append({

            "left_rule": left_rule,
            "right_rule": right_rule
        })

    if not parsed_hypotheses:
        return None

    return {
        "hypotheses": parsed_hypotheses[:20]
    }


#massimo di token in uscita per questo test
def max_tokens(ctx):

    return max(
        int(ctx.experiment["max_output_tokens"]),
        int(ctx.experiment.get("test3_max_output_tokens", 3072))
    )


#PREPARAZIONE DEI TASK DEL TERZO TEST
def prepare(ctx):

    #utilizziamo gli stessi problemi del Test 1 (già limitati dal pilot, se attivo)
    test1_tasks = test1.prepare(ctx)

    TEST3_TASKS = []

    for task in test1_tasks:

        image_path = Path(task["image_path"])

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Matrice non trovata: {image_path}"
            )

        TEST3_TASKS.append({

            "task_id": (
                f"generate::{task['dataset']}::{task['problem_id']}"
            ),

            "dataset": task["dataset"],
            "problem_id": task["problem_id"],

            "image_path": image_path,

            #riferimento utilizzato esclusivamente dal revisore
            "reference": task["reference"]
        })

    #controlliamo che non ci siano task duplicati
    task_ids = [
        task["task_id"]
        for task in TEST3_TASKS
    ]

    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Sono presenti task duplicati nel Test 3.")

    return TEST3_TASKS


def task_key(item):
    return str(item["task_id"])


def task_label(task):
    return f"{task['dataset']} - {task['problem_id']}"


def new_record(ctx, task, model_name):

    relative_image_path = relative_to_root(Path(task["image_path"]), ctx.root)

    return {

        "test": "test_3_generation_20",

        "task_id": task["task_id"],

        "model": ctx.active_model,
        "model_label": ctx.model_label,
        "server_model_name": model_name,

        "dataset": task["dataset"],
        "problem_id": task["problem_id"],

        "board_path": relative_image_path,
        "image_path": relative_image_path,
        "input_images": [relative_image_path],

        #riferimento conservato soltanto per la valutazione
        "reference": task["reference"],

        "thinking_enabled": ctx.experiment["thinking_enabled"],
        "reasoning_budget": ctx.server["reasoning_budget"],
        "max_output_tokens": max_tokens(ctx),

        "prompt_version": "test3_v2_schema20_concise",

        "raw_response": None,
        "reasoning_response": None,
        "parsed_response": None,

        "num_hypotheses": 0,

        "status": "pending",

        "finish_reason": None,
        "usage": None,
        "timings": None,
        "elapsed_seconds": None
    }


def build_payload(ctx, task, model_name):

    #convertiamo la matrice
    image_data_url = image_to_data_url(Path(task["image_path"]))

    #prepariamo il payload multimodale
    payload = {

        "model": model_name,

        #generazione vincolata tramite JSON Schema
        "response_format": {

            "type": "json_schema",

            "json_schema": {

                "name": "test3_hypotheses",

                "schema": TEST3_RESPONSE_SCHEMA
            }
        },

        "messages": [

            {
                "role": "system",
                "content": system_prompt_test3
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
                        "text": user_prompt_test3
                    }
                ]
            }
        ]
    }

    payload.update(sampling_params(ctx, max_tokens(ctx)))

    return payload


#analizziamo la risposta
def interpret(record, task, raw_response, reasoning_response, finish_reason):

    parsed = parse_test3_response(raw_response)

    if parsed is not None:

        record["parsed_response"] = parsed

        hypotheses = parsed["hypotheses"]

        record["num_hypotheses"] = len(hypotheses)

        #20 coppie complete e con entrambe le regole
        if len(hypotheses) == 20:

            record["status"] = "valid_output"

        elif finish_reason == "length":

            record["status"] = "truncated_output"

        else:

            record["status"] = "incomplete_output"

    elif finish_reason == "length":

        record["status"] = "truncated_output"

    elif reasoning_response and not raw_response.strip():

        record["status"] = "reasoning_without_final"

    elif not raw_response.strip():

        record["status"] = "empty_output"

    else:

        record["status"] = "invalid_output_format"
