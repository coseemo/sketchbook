#caricamento degli indici prodotti da build-datasets e controllo delle immagini
import json
from pathlib import Path

import pandas as pd
from PIL import Image


#CONTROLLO DEGLI INDICI
def manifest_paths(ctx):

    datasets = ctx.config["datasets"]

    #controlliamo che i manifest principali esistano
    return {
        "KANDY Bongard": ctx.kandy_dir / datasets["kandy"]["manifest"],
        "Bongard-RWR+": ctx.rwr_dir / datasets["rwr_plus"]["manifest"],
        "Intersezione": ctx.overlap_dir / datasets["overlap"]["manifest"],
        "Immagini intersezione": ctx.overlap_dir / datasets["overlap"]["image_manifest"],
        "Cross-dataset": ctx.overlap_dir / datasets["overlap"]["cross_test_manifest"]
    }


def load_manifests(ctx):

    paths = manifest_paths(ctx)

    missing = [str(path) for path in paths.values() if not path.is_file()]

    if missing:
        raise FileNotFoundError(
            "Mancano alcuni manifest. Esegui prima: python -m sketchbook build-datasets\n" +
            "\n".join(missing)
        )

    #leggiamo i manifest
    return {
        "kandy": pd.read_csv(paths["KANDY Bongard"]),
        "rwr": pd.read_csv(paths["Bongard-RWR+"]),
        "overlap": pd.read_csv(paths["Intersezione"]),
        "overlap_images": pd.read_csv(paths["Immagini intersezione"]),
        "cross_test": pd.read_csv(paths["Cross-dataset"])
    }


#CONTROLLO IMMAGINI
def check_images(ctx, logger):

    manifests = load_manifests(ctx)

    #raccogliamo tutti i percorsi delle immagini
    image_paths = {}

    def add_images(name, folder, paths):
        for path in paths:
            full_path = folder / path
            image_paths[str(full_path)] = (name, full_path)

    #immagini KANDY
    for _, row in manifests["kandy"].iterrows():

        for column in ["positive_images", "negative_images"]:
            add_images("KANDY", ctx.kandy_dir, json.loads(row[column]))

        add_images("KANDY", ctx.kandy_dir, [
            row["whole_image"],
            row["left_image"],
            row["right_image"]
        ])

    #immagini Bongard-RWR+
    for _, row in manifests["rwr"].iterrows():

        for column in ["left_context", "right_context"]:
            add_images("RWR+", ctx.rwr_dir, json.loads(row[column]))

        add_images("RWR+", ctx.rwr_dir, [
            row["left_test"],
            row["right_test"],
            row["whole_image"],
            row["left_side_image"],
            row["right_side_image"]
        ])

    #immagini dell'intersezione
    add_images(
        "Intersezione",
        ctx.overlap_dir,
        manifests["overlap_images"]["output_image"].tolist()
    )

    for _, row in manifests["overlap"].iterrows():
        add_images("Intersezione", ctx.overlap_dir, [
            row["whole_image"],
            row["left_image"],
            row["right_image"]
        ])

    #immagini degli episodi cross-dataset
    for _, row in manifests["cross_test"].iterrows():

        for column in ["left_context_kandy", "right_context_kandy"]:
            add_images("Cross-dataset", ctx.overlap_dir, json.loads(row[column]))

        add_images("Cross-dataset", ctx.overlap_dir, [row["target_image"]])

    #verifichiamo esistenza e leggibilità
    missing = []
    unreadable = []
    checked = []

    for name, path in image_paths.values():

        if not path.is_file():
            missing.append((name, str(path)))
            continue

        try:
            with Image.open(path) as image:
                image.load()

            checked.append(name)

        except Exception as error:
            unreadable.append((name, str(path), str(error)))

    #mostriamo i risultati
    logger.info(f"Problemi KANDY Bongard: {len(manifests['kandy'])}")
    logger.info(f"Profili Bongard-RWR+: {len(manifests['rwr'])}")
    logger.info(f"Problemi di intersezione: {len(manifests['overlap'])}")
    logger.info(f"Episodi cross-dataset: {len(manifests['cross_test'])}")
    logger.info(f"Immagini da controllare: {len(image_paths)}")
    logger.info(f"Immagini leggibili: {len(checked)}")
    logger.info(f"Immagini mancanti: {len(missing)}")
    logger.info(f"Immagini non leggibili: {len(unreadable)}")

    for name, path in missing:
        logger.error(f"mancante: {name} {path}")

    for name, path, error in unreadable:
        logger.error(f"non leggibile: {name} {path} {error}")

    if missing or unreadable:
        raise ValueError("Il controllo delle immagini non è stato superato.")

    logger.info("Tutte le immagini sono presenti e leggibili.")


#associamo i concetti ai problemi kandy
def load_kandy_test_data(ctx, manifests):

    #carichiamo il catalogo dei concetti kandy
    concepts_path = ctx.processed_dir / "metadata" / "concept_comparison_kandy_rwr.csv"

    if not concepts_path.is_file():
        raise FileNotFoundError("Catalogo dei concetti KANDY non trovato.")

    kandy_concepts = pd.read_csv(concepts_path)

    #recuperiamo un solo concetto per problema
    kandy_concepts = kandy_concepts[
        ["problem_id", "kandy_concept"]
    ].drop_duplicates()

    if kandy_concepts["problem_id"].duplicated().any():
        raise ValueError("Sono presenti più concetti per lo stesso problema KANDY.")

    kandy_test_data = manifests["kandy"].merge(
        kandy_concepts,
        on="problem_id",
        how="left",
        validate="one_to_one"
    )

    if kandy_test_data["kandy_concept"].isna().any():
        raise ValueError("Alcuni problemi KANDY non hanno un concetto di riferimento.")

    return kandy_test_data


#selezioniamo i problemi da utilizzare: in pilot ne basta un numero ridotto
def select_problems(ctx, kandy_test_data, rwr_manifest):

    run_mode = ctx.experiment["run_mode"]
    pilot_limit = int(ctx.experiment["pilot_limit"])

    if run_mode == "pilot":

        if pilot_limit < 1:
            raise ValueError("PILOT_LIMIT deve essere almeno 1.")

        return kandy_test_data.head(pilot_limit), rwr_manifest.head(pilot_limit)

    elif run_mode == "full":

        return kandy_test_data, rwr_manifest.copy()

    raise ValueError("RUN_MODE deve essere pilot oppure full.")


def parse_image_list(value):

    if isinstance(value, list):
        paths = value

    elif pd.isna(value) or str(value).strip() == "":
        return []

    else:
        paths = json.loads(value)

    if not isinstance(paths, list):
        raise ValueError(
            "Il manifest deve contenere un elenco di immagini."
        )

    return [
        (index, str(path).strip())
        for index, path in enumerate(paths)
        if path is not None and str(path).strip()
    ]
