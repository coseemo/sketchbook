#funzioni condivise da tutti i moduli
import base64
import copy
import json
import logging
import mimetypes
import os
import sys
from pathlib import Path

import yaml


#cerchiamo la cartella principale del progetto
def find_project_root():

    #si può forzare con una variabile d'ambiente
    forced = os.environ.get("SKETCHBOOK_ROOT")

    if forced:
        return Path(forced).expanduser().resolve()

    for folder in [Path.cwd(), *Path.cwd().parents]:
        if (folder / "configs" / "config_vlm.yaml").is_file():
            return folder

    #in alternativa la cartella che contiene il pacchetto
    return Path(__file__).resolve().parent.parent


#unisce due dizionari: i valori di override sostituiscono quelli di base
def deep_merge(base, override):

    merged = copy.deepcopy(base or {})

    for key, value in (override or {}).items():

        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)

    return merged


#carichiamo la configurazione esterna
def load_config(model=None, root=None):

    root = Path(root) if root else find_project_root()
    config_path = root / "configs" / "config_vlm.yaml"

    if not config_path.is_file():
        raise FileNotFoundError(
            f"File di configurazione non trovato: {config_path}. "
            "Inserisci config_vlm.yaml nella cartella configs."
        )

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Il file config_vlm.yaml non contiene una configurazione valida.")

    #priorità: argomento da riga di comando, variabile d'ambiente, file yaml
    selected = model or os.environ.get("VLM_MODEL")

    if selected:
        config["models"]["active"] = selected

    active = config["models"]["active"]

    if active not in config["models"]["available"]:
        raise ValueError(
            f"Modello non riconosciuto: {active}. "
            f"Disponibili: {list(config['models']['available'])}"
        )

    config["_config_path"] = str(config_path)

    return config


#cartella della cache hugging face: se è impostata HF_HOME o HF_HUB_CACHE ha la precedenza sul file yaml
def hf_hub_dir(config):

    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()

    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"

    return Path(config["models"]["hf_cache_dir"]).expanduser()


#contenitore con tutti i percorsi e le impostazioni risolte per il modello attivo
class Context:

    def __init__(self, model=None, mode=None):

        self.root = find_project_root()
        self.config = load_config(model, self.root)

        self.active_model = self.config["models"]["active"]
        self.model_info = self.config["models"]["available"][self.active_model]
        self.model_label = self.model_info["label"]

        #le impostazioni del singolo modello sovrascrivono quelle globali
        self.server = deep_merge(self.config["server"], self.model_info.get("server"))
        self.experiment = deep_merge(self.config["experiment"], self.model_info.get("experiment"))

        if mode:
            if mode not in ("pilot", "full"):
                raise ValueError("mode deve essere pilot oppure full.")
            self.experiment["run_mode"] = mode

        paths = self.config["paths"]
        datasets = self.config["datasets"]

        #cartelle dei dataset
        self.data_dir = self.root / "data"
        self.processed_dir = self.root / paths["processed_dir"]
        self.kandy_dir = self.processed_dir / datasets["kandy"]["folder"]
        self.rwr_dir = self.processed_dir / datasets["rwr_plus"]["folder"]
        self.overlap_dir = self.processed_dir / datasets["overlap"]["folder"]

        #cartelle di risultati e log
        self.results_dir = self.root / paths["results_dir"]
        self.experiments_dir = self.root / paths["experiments_dir"]
        self.logs_dir = self.root / paths.get("logs_dir", "logs")
        self.model_results_dir = self.experiments_dir / self.active_model

        #cartella della cache hugging face
        self.hf_hub_dir = hf_hub_dir(self.config)

        #indirizzo del server llama.cpp
        self.base_url = f"http://{self.server['host']}:{int(self.server['port'])}/v1"
        self.health_url = f"http://{self.server['host']}:{int(self.server['port'])}/health"

        #chiave api opzionale, si imposta con: export VLM_API_KEY=...
        self.api_key = os.environ.get("VLM_API_KEY") or None

    def make_dirs(self):

        for folder in [self.results_dir, self.experiments_dir, self.logs_dir, self.model_results_dir]:
            folder.mkdir(parents=True, exist_ok=True)

    def headers(self):

        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}

        return {}


#logger che scrive sia a schermo sia su file, così si può seguire con tail -f
def setup_logging(name, logs_dir=None):

    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    if logs_dir:
        Path(logs_dir).mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(Path(logs_dir) / f"{name}.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


#lettura jsonl
def read_jsonl(path):

    records = []

    with Path(path).open("r", encoding="utf-8") as file:

        for number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"JSON non valido in {Path(path).name}, riga {number}: {error}"
                )

    return records


#convertiamo l'immagine in base64
#in questo modo possiamo inserire
#l'immagine sotto forma di testo
#direttamente all'interno del json
#con cui facciamo la richiesta http
def image_to_data_url(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Immagine non trovata: {image_path}")

    mime_type, _ = mimetypes.guess_type(image_path.name)

    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError(f"Formato immagine non riconosciuto: {image_path}")

    encoded = base64.b64encode(image_path.read_bytes()).decode("utf-8")

    return f"data:{mime_type};base64,{encoded}"


#percorso relativo al progetto, quando possibile
def relative_to_root(path, root):

    try:
        return str(Path(path).relative_to(root))

    except ValueError:
        return str(path)
