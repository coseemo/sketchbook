#calcola le metriche comparative dei test 1, 2 e 3 sui risultati salvati
#python -m sketchbook metrics --test 1 2 3 [--models qwen35_2b qwen38_27b] [--pair qwen35_2b qwen38_27b]
from .common import Context, setup_logging

PREFIXES = {
    "1": "test_1_rule_induction",
    "2": "test_2_rule_application",
    "3": "test_3_generation_20"
}


#modelli del config che hanno risultati per il test richiesto
def detect_models(ctx, test):

    found = []

    for key in ctx.config["models"]["available"]:

        folder = ctx.experiments_dir / key

        if folder.is_dir() and list(folder.glob(f"{PREFIXES[test]}*.jsonl")):
            found.append(key)

    return found


def run(tests, models=None, pair=None):

    from .analysis import test1_metrics, test2_metrics, test3_metrics

    modules = {"1": test1_metrics, "2": test2_metrics, "3": test3_metrics}

    ctx = Context()
    logger = setup_logging("metrics", ctx.logs_dir)

    available = ctx.config["models"]["available"]

    for test in (["1", "2", "3"] if "all" in tests else tests):

        selected = models or detect_models(ctx, test)

        if not selected:
            logger.warning(f"Test {test}: nessun risultato trovato in {ctx.experiments_dir}, salto.")
            continue

        labels = {key: available[key]["label"] for key in selected}

        #il confronto diretto è tra due modelli: di default i primi due
        chosen_pair = tuple(pair) if pair else (tuple(selected[:2]) if len(selected) >= 2 else None)

        logger.info(f"\n{'=' * 70}\nMETRICHE TEST {test} - modelli: {selected} | confronto diretto: {chosen_pair}\n{'=' * 70}")

        try:
            modules[test].run(ctx.experiments_dir, labels, chosen_pair)

        except FileNotFoundError as error:

            logger.error(f"Test {test}: {error}")

            if test in ("1", "3"):
                logger.error(
                    "Questo test richiede le revisioni manuali (review_<modello>_<test>.jsonl). "
                    "Si creano in locale con tools/review_vlm_app.py a partire dai risultati scaricati."
                )
