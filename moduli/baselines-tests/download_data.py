#scarica i dataset originali dentro data/
#python -m sketchbook download-data [--only easy hard kandy_bongard rwr_plus] [--force]
import shutil
import time
import zipfile
from pathlib import Path

import requests

from .common import Context, setup_logging


#file che indicano che un dataset è già stato scaricato ed estratto correttamente
KANDY_MARKERS = {
    "easy": ["samples/sets/train/annotations.csv", "samples/sets/val/annotations.csv", "samples/sets/test/annotations.csv"],
    "hard": ["samples/sets/train/annotations.csv", "samples/sets/val/annotations.csv", "samples/sets/test/annotations.csv"],
    "kandy_bongard": ["foundalis_100", "foundalis_224", "grid"]
}


def is_complete(folder, markers):

    folder = Path(folder)
    return folder.is_dir() and all((folder / marker).exists() for marker in markers)


#scarica un file mostrando l'avanzamento, con qualche tentativo in caso di errori di rete
def download_file(url, destination, logger, attempts=3):

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, attempts + 1):

        try:
            with requests.get(url, stream=True, timeout=60) as response:

                response.raise_for_status()

                total = int(response.headers.get("content-length", 0))
                done = 0
                next_report = 10

                with open(destination, "wb") as file:

                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        file.write(chunk)
                        done += len(chunk)

                        if total and done / total * 100 >= next_report:
                            logger.info(f"  {destination.name}: {next_report}%")
                            next_report += 10

            return destination

        except requests.exceptions.RequestException as error:

            logger.warning(f"Tentativo {attempt}/{attempts} fallito per {url}: {error}")
            time.sleep(3 * attempt)

    raise RuntimeError(f"Download non riuscito: {url}")


def download_kandy(ctx, name, spec, force, logger):

    destination = ctx.data_dir / spec["destination"]
    markers = KANDY_MARKERS[name]

    if is_complete(destination, markers) and not force:
        logger.info(f"{name}: già presente in {destination}")
        return destination

    if destination.exists():
        shutil.rmtree(destination)

    base_url = ctx.config["downloads"]["kandy"]["base_url"].rstrip("/")
    url = f"{base_url}/{spec['zip']}"
    zip_path = ctx.data_dir / "_downloads" / spec["zip"]

    logger.info(f"{name}: scarico {url}")
    download_file(url, zip_path, logger)

    #gli zip contengono già la struttura samples/sets/... o foundalis_*/
    logger.info(f"{name}: estraggo in {destination}")
    destination.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(destination)

    if not is_complete(destination, markers):
        raise RuntimeError(
            f"{name}: struttura inattesa dopo l'estrazione in {destination}. "
            f"Mi aspettavo: {markers}"
        )

    zip_path.unlink(missing_ok=True)
    logger.info(f"{name}: OK")

    return destination


def download_rwr(ctx, force, logger):

    from huggingface_hub import snapshot_download

    spec = ctx.config["downloads"]["rwr_plus"]
    destination = ctx.data_dir / spec["destination"]

    if (destination / "dataset.json").is_file() and (destination / "images").is_dir() and not force:
        logger.info(f"rwr_plus: già presente in {destination}")
        return destination

    destination.mkdir(parents=True, exist_ok=True)

    #scarichiamo il repository hugging face
    logger.info(f"rwr_plus: scarico {spec['repo_id']} da hugging face")

    snapshot_download(
        repo_id=spec["repo_id"],
        repo_type=spec["repo_type"],
        local_dir=str(destination)
    )

    if not (destination / "dataset.json").is_file():
        raise RuntimeError(f"rwr_plus: dataset.json non trovato in {destination}")

    logger.info("rwr_plus: OK")

    return destination


#controlla che tutti i dataset siano presenti
def verify(ctx, logger, wanted):

    ok = True

    for name, markers in KANDY_MARKERS.items():

        if name not in wanted:
            continue

        spec = ctx.config["downloads"]["kandy"]["files"][name]
        folder = ctx.data_dir / spec["destination"]
        present = is_complete(folder, markers)
        ok = ok and present

        logger.info(f"{name}: {'OK' if present else 'MANCANTE'} - {folder}")

    if "rwr_plus" in wanted:
        rwr = ctx.data_dir / ctx.config["downloads"]["rwr_plus"]["destination"]
        present = (rwr / "dataset.json").is_file()
        ok = ok and present

        logger.info(f"rwr_plus: {'OK' if present else 'MANCANTE'} - {rwr}")

    return ok


def run(only=None, force=False, model=None):

    ctx = Context(model=model)
    ctx.make_dirs()
    logger = setup_logging("download_data", ctx.logs_dir)

    wanted = only or ["easy", "hard", "kandy_bongard", "rwr_plus"]

    for name in wanted:

        if name == "rwr_plus":
            download_rwr(ctx, force, logger)

        elif name in KANDY_MARKERS:
            spec = ctx.config["downloads"]["kandy"]["files"][name]
            download_kandy(ctx, name, spec, force, logger)

        else:
            raise ValueError(f"Dataset sconosciuto: {name}")

    logger.info("\nVerifica finale:")

    if not verify(ctx, logger, wanted):
        raise SystemExit("Alcuni dataset risultano mancanti.")
