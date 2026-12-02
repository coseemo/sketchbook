#utilità condivise dai moduli delle metriche (dalla cella "preparazione delle metriche" del notebook)
import re
from pathlib import Path

import pandas as pd


#le tabelle vengono stampate sul terminale al posto di display()
def show(obj):

    if hasattr(obj, "to_string"):
        with pd.option_context("display.max_rows", 60, "display.max_colwidth", 80, "display.width", 200):
            print(obj)
    else:
        print(obj)


#nomi brevi dei modelli usati nei file review_<nome>_<numero test>.jsonl
REVIEW_MODEL_NAMES = {
    "qwen35_2b": "qwen",
    "gemma4_e2b_it": "gemma"
}


def review_file(experiments_dir, model_key, test_number):

    #es. results/vlm_preliminary/gemma4_e2b_it/review_gemma_1.jsonl
    short_name = REVIEW_MODEL_NAMES.get(model_key)

    if short_name is None:
        match = re.match(r"[A-Za-z]+", str(model_key))
        short_name = match.group(0).lower() if match else "model"

    return (
        Path(experiments_dir) / model_key /
        f"review_{short_name}_{test_number}.jsonl"
    )
