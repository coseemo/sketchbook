#PRIMO TEST - induzione della regola
#il modello riceve in input una matrice Bongard completa e deve individuare
#autonomamente i concetti visivi che caratterizzano i due gruppi
#il test viene applicato sia al dataset KANDY Bongard sia a Bongard-RWR+
import re

from ..common import image_to_data_url, relative_to_root
from .client import sampling_params
from .data import load_kandy_test_data, load_manifests, select_problems

TEST_NAME = "test_1_rule_induction"
FILE_PREFIX = "test_1_rule_induction"


system_prompt = """
    You are an expert in visual concept learning and Bongard problems.

    A Bongard problem consists of two groups of images, LEFT and RIGHT.
    Every image of the LEFT group satisfies one hidden concept and no
    image of the RIGHT group does. The RIGHT group is often defined by
    the opposite of that concept, or simply by its absence.

    The input is one composite image arranged as a grid of 4 columns
    and 3 rows. Columns 1 and 2 hold the LEFT group, columns 3 and 4
    hold the RIGHT group. Each group has up to six examples.
    Completely blank cells are empty placeholders: ignore them.

    The concept is abstract. It describes a property or relation shared
    by all the examples of a group, not what the objects are called.
    Concepts of this kind include:
    - the number of objects
    - the presence or absence of a given shape, color or size
    - the position of objects (left, right, top, bottom, center) and their order in a row
    - arrangement and symmetry (for example a sequence that reads the same in both directions)
    - objects that share, or do not share, the same color or the same shape
    - several shapes combined into a recognizable structure (house, car, tower, wagon, traffic light)
    - in photographs or drawings: shape, pattern, count, arrangement or relation, not the subject matter

    How to work:
    1. Look at each non-empty example and note what varies: count, shapes, colors, sizes, positions, arrangement.
    2. A property that varies inside one group cannot be the rule. Look for
       a property that is constant within LEFT and absent from RIGHT.
    3. Pick the simplest candidate rule and check it against every example
       of both groups. A single counterexample means the rule is wrong:
       move on to the next candidate.
    4. Stop as soon as one rule explains all the examples. Do not check the
       same candidate again and again.
    5. Write each rule as a property that can be checked on a single image.
       If one group is defined by the absence of the other group's concept,
       say so explicitly (for example "contains a triangle" and
       "contains no triangle").
"""

user_prompt = """
    Analyze the attached Bongard matrix (4 columns, 3 rows).

    Columns 1 and 2 are the LEFT group.
    Columns 3 and 4 are the RIGHT group.
    Completely blank white cells are unused placeholders, not examples.

    Find the concept that every LEFT example satisfies and no RIGHT
    example satisfies, and state what defines each group.

    Return exactly two lines:

    LEFT_RULE: [defining concept of the left group]
    RIGHT_RULE: [defining concept of the right group]

    Use one concise sentence for each rule.
    Do not include introductory text, explanations or markdown.
"""


#funzione per estrarre le regole dalla risposta
def parse_rules(raw_response):

    text = re.sub(r"```[a-zA-Z]*|```", "", raw_response)

    values = {}
    current_field = None

    for line in text.splitlines():

        line = line.strip().strip("*").strip()
        line = re.sub(r"^[-*]\s*", "", line)

        match = re.match(
            r"^(LEFT[_ ]RULE|RIGHT[_ ]RULE)\s*:\s*(.*)$",
            line,
            re.IGNORECASE
        )

        if match:

            current_field = match.group(1).upper().replace(" ", "_")
            values[current_field] = match.group(2).strip()

        elif current_field and line:

            values[current_field] += " " + line

    #controlliamo che entrambe le regole siano presenti
    left_rule = values.get("LEFT_RULE", "")
    right_rule = values.get("RIGHT_RULE", "")

    if not left_rule or not right_rule:
        return None

    return {
        "left_rule": left_rule,
        "right_rule": right_rule
    }


#PREPARAZIONE DEI TASK
def prepare(ctx):

    manifests = load_manifests(ctx)
    kandy_test_data = load_kandy_test_data(ctx, manifests)

    #selezioniamo i problemi da utilizzare
    kandy_test_data, rwr_test_data = select_problems(ctx, kandy_test_data, manifests["rwr"])

    #prepariamo l'elenco dei problemi
    test1_tasks = []

    for _, row in kandy_test_data.iterrows():

        test1_tasks.append({
            "dataset": "KANDY",
            "problem_id": row["problem_id"],
            "image_path": ctx.kandy_dir / row["whole_image"],
            "reference": {
                "concept": row["kandy_concept"],
                "positive_side": "left",
                "negative_side": "right"
            }
        })

    for _, row in rwr_test_data.iterrows():

        test1_tasks.append({
            "dataset": "RWR+",
            "problem_id": row["profile_id"],
            "image_path": ctx.rwr_dir / row["whole_image"],
            "reference": {
                "left_concept": row["left_concept"],
                "right_concept": row["right_concept"]
            }
        })

    #controlliamo i problemi selezionati
    for task in test1_tasks:

        if not task["image_path"].is_file():
            raise FileNotFoundError(
                f"Immagine non trovata: {task['image_path']}"
            )

    return test1_tasks


def task_key(item):

    #i task hanno dataset e problem_id, i record salvati hanno gli stessi campi
    return (str(item["dataset"]), str(item["problem_id"]))


def task_label(task):
    return f"{task['dataset']} - {task['problem_id']}"


def new_record(ctx, task, model_name):

    return {
        "test": TEST_NAME,
        "model": ctx.active_model,
        "dataset": task["dataset"],
        "problem_id": task["problem_id"],
        "image_path": relative_to_root(task["image_path"], ctx.root),
        "reference": task["reference"],
        "thinking_enabled": ctx.experiment["thinking_enabled"],
        "reasoning_budget": ctx.server["reasoning_budget"],
        "max_output_tokens": ctx.experiment["max_output_tokens"],
        "prompt_version": "v3",
        "raw_response": None,
        "reasoning_response": None,
        "parsed_response": None,
        "status": "pending",
        "finish_reason": None,
        "usage": None,
        "elapsed_seconds": None,
        "semantic_review": "pending"
    }


def build_payload(ctx, task, model_name):

    #convertiamo la matrice in base64
    image_data_url = image_to_data_url(task["image_path"])

    #prepariamo la richiesta al modello
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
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
                        "text": user_prompt
                    }
                ]
            }
        ]
    }

    payload.update(sampling_params(ctx, ctx.experiment["max_output_tokens"]))

    return payload


#controlliamo il formato della risposta
def interpret(record, task, raw_response, reasoning_response, finish_reason):

    if not raw_response.strip():

        if reasoning_response:
            record["status"] = "reasoning_without_final"
        else:
            record["status"] = "empty_output"

    else:

        parsed_response = parse_rules(raw_response)

        if parsed_response is None:

            if finish_reason == "length":
                record["status"] = "truncated_output"
            else:
                record["status"] = "invalid_output_format"

        else:

            record["parsed_response"] = parsed_response
            record["status"] = "valid_output"
