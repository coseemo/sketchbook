#analisi esplorativa dei dataset (versione da riga di comando del notebook 1_1-EDA)
#python -m sketchbook eda [--only easy hard kandy_bongard rwr_plus]
#i grafici vengono salvati in results/dataset_exploration/<dataset>/
import ast
#permette di trasformate una stringa di dati in una struttura dati di python
#es.: "[1,2,3]" -> [1, 2, 3]
import hashlib
import json
import shutil
from collections import Counter
#mi permette di contare quante volte un elemento compare in una sequenza
from pathlib import Path
#mi permette di gestire più agilmente i percorsi

import matplotlib

#backend senza display: i grafici vengono solo salvati su file
matplotlib.use("Agg")

import matplotlib.pyplot as plt
#matplotlib per grafici
import pandas as pd
#pandas per gestione dati tabellari
from PIL import Image
#pillow per lavorare con le immagini

from .common import find_project_root

PROJECT_ROOT = find_project_root()
#ottengo la cartella di lavoro corrente

#creo i vari percorsi/file in cui salvare i risultati
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "dataset_exploration"

#nome esteso e abbreviato di ciascuno split, usati nei titoli dei grafici
SPLITS = [
    ("train", "Train", "Training"),
    ("val", "Validation", "Validation"),
    ("test", "Test", "Test")
]

TASK_NAMES = {

    "easy": {
        0: "triangle vs any",
        1: "square vs any",
        2: "circle vs any",
        3: "red vs any",
        4: "green vs any",
        5: "blue vs any",
        6: "cyan vs any",
        7: "magenta vs any",
        8: "yellow vs any",
        9: "red triangle on the right",
        10: "red triangle on the right and arbitrary objects",
        11: "red triangle on the right and at least one circle and arbitrary objects",
        12: "red triangle on the right and at least one blue object and arbitrary objects",
        13: "triangle and square, same color",
        14: "palindrome aba",
        15: "house",
        16: "car",
        17: "tower",
        18: "wagon",
        19: "traffic light",
    },

    "hard": {
        0: "dimers same color",
        1: "dimers same shape",
        2: "trimers same color",
        3: "trimers same shape",
        4: "exists house",
        5: "exists car",
        6: "exists tower",
        7: "exists wagon",
        8: "traffic light",
        9: "for each group exists shared shape",
        10: "for each group exists shared color",
        11: "for each group exists shared named object",
        12: "flat palindromes",
        13: "pseudo palindrome",
        14: "pseudo palindrome with named objects",
        15: "odd same color even same shape",
        16: "if traffic light then car, else if house then tower",
        17: "universal if traffic light then car, else if house then tower",
    }
}

#task di cui salviamo alcuni esempi
EXAMPLE_TASKS = {
    "easy": [0, 9, 11, 14, 19],
    "hard": [0, 4, 5, 6, 7, 17]
}


def save_figure(path, dpi=200):

    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close("all")


def iter_objects(symbol):
    for position, objects in symbol.items():
        for obj in objects:
            yield position, obj

#funzione "comoda" che ci servira' dopo,
#prendiamo la lista delle descrizioni simboliche e,
#ogni volta che chiamiamo la funzione, questa
#ci restituisce "on the fly" la coppia position, object successiva


def count_objects(symbol):
    return sum(len(objects) for objects in symbol.values())
#questa funzione ci permette di ottenere il numero totale di oggetti per descrizione simbolica


def extract_concepts(symbol):
    objects = list(iter_objects(symbol))

    if not objects:
        return {
            "position": None,
            "shape": None,
            "color": None,
            "size": None,
            "num_objects": 0,
        }

    position, obj = objects[0]

    return {
        "position": position,
        "shape": obj.get("shape"),
        "color": obj.get("color"),
        "size": obj.get("size"),
        "num_objects": len(objects),
    }
#questa funzione serve per, data una descrizione simbolica ottenerne
#i concetti interpretabili, estrarne alcune proprietà
#interpretabili dell'oggetto e il numero totale di oggetti presenti.


#KANDY EASY / HARD
def eda_kandy(level):

    task_names = TASK_NAMES[level]

    DATA_DIR = PROJECT_ROOT / "data" / level / "samples" / "sets"
    plots_dir = PLOTS_DIR / f"kandy_{level}"
    plots_dir.mkdir(parents=True, exist_ok=True)
    #crea la cartella in cui salviamo tutti i risultati

    print(f"\n{'=' * 70}\nKANDY {level.upper()}\n{'=' * 70}")
    print("Project root:", PROJECT_ROOT)

    dirs = {name: DATA_DIR / name for name, _, _ in SPLITS}

    for name, path in dirs.items():
        print(f"{name} directory:", path)

    #estraiamo i contenuti dai csv del dataset
    dfs = {name: pd.read_csv(dirs[name] / "annotations.csv") for name, _, _ in SPLITS}

    #verifichiamo la grandezza del dataset
    for name, short, long in SPLITS:
        print(f"{long} samples:", len(dfs[name]))

    #mostriamo i primi esempi del dataset di training
    print(dfs["train"].head())

    #andiamo a osservare alcune caratteristiche riassuntive sul dataset di training
    dfs["train"].info()

    #andiamo a contare quanti task differenti abbiamo
    for name, short, long in SPLITS:
        print("Number of tasks:", dfs[name]["task_id"].nunique())
        print(f"{long} samples:", len(dfs[name]))

        #contiamo quanti esempi per task abbiamo e li ordiniamo per numero di valori
        print("\nSamples per task:")
        print(dfs[name]["task_id"].value_counts().sort_index())

    #andiamo a plottare la distribuzione dei task:
    #nel training set tutti i task hanno lo stesso numero di esempi
    for name, short, long in SPLITS:

        task_distribution = dfs[name]["task_id"].value_counts().sort_index()

        ax = task_distribution.plot(
            kind="bar",
            figsize=(12, 4),
            title=f"{long} samples per task",
        )
        ax.set_xlabel("Task ID")
        ax.set_ylabel("Number of samples")
        plt.tight_layout()

        save_figure(plots_dir / f"task_distribution_{name}.png")

    #andiamo a vedere come sono distribuite le label, cioè quanti esempi positivi e negativi abbiamo per ciascuna classe
    label_distribution = {}

    for name, short, long in SPLITS:
        label_distribution[name] = dfs[name]["label"].value_counts().sort_index()
        print(label_distribution[name])

    #andiamo a plottare la distribuzione della label e notiamo che ci sono
    #più esempi negativi (ciò che non è)
    #che esempi positivi (ciò che è)
    for name, short, long in SPLITS:

        ax = label_distribution[name].plot(
            kind="bar",
            figsize=(5, 4),
            title=f"Global label distribution - {short}",
        )
        ax.set_xlabel("Label")
        ax.set_ylabel("Number of samples")
        plt.tight_layout()

        save_figure(plots_dir / f"label_distribution_{name}.png")

    majority_baseline = dfs["train"]["label"].value_counts(normalize=True).max()
    print(f"Majority baseline accuracy: {majority_baseline:.2%}")
    #andiamo ora a contare gli esempi per classe in percentuale ed estraiamo la percentuale più ampia,
    #in particolare, c'interesserà che il nostro modello superi questa percentuale di accuracy
    #e non che classifiche semplicemente tutto il dataset come la classe maggioritaria

    #raggruppo il dataset per task_id e vado a contare le label per ciascun task
    #e aggiungo le colonne con negativi e rapporto tra esempi positivi ed esempi totali
    task_labels = {}

    for name, short, long in SPLITS:

        table = (
            dfs[name].groupby("task_id")["label"]
            .agg(total="count", positives="sum")
        )

        table["negatives"] = table["total"] - table["positives"]
        table["positive_ratio"] = table["positives"] / table["total"]

        task_labels[name] = table
        print(table)

    #siccome la distribuzione degli esempi positivi tra i vari task varia,
    #ed è spesso sbilanciata, dovremo utilizzare anche metriche diverse
    #per valutare i modelli:
    #precision, recall, F1
    for name, short, long in SPLITS:

        ax = task_labels[name]["positive_ratio"].plot(
            kind="bar",
            figsize=(12, 4),
            title=f"Positive-label ratio by task - {short}",
        )
        ax.set_xlabel("Task ID")
        ax.set_ylabel("Positive ratio")

        #nota: come nel notebook, la linea tratteggiata usa il rapporto globale del train in tutti i grafici
        plt.axhline(
            dfs["train"]["label"].mean(),
            linestyle="--",
            label="Global positive ratio",
        )

        plt.legend()
        plt.tight_layout()

        save_figure(plots_dir / f"positive_ratio_{name}.png")

    #nel dataset gli esempi sono costruiti a partire dal "symbol" ovvero:
    #si hanno delle stringhe in un file yaml e tramite un generatore:
    #
    #qui andiamo a utilizzare ast per trasformare ciascuna stringa
    #dizionario python, questo ci servirà per estrarre alcune
    #statistiche importanti dai dati, in particolare:
    #quante volte un certo concetto è stato utilizzato.
    for name, short, long in SPLITS:
        dfs[name]["symbol_parsed"] = dfs[name]["symbol"].apply(ast.literal_eval)

    print(dfs["train"][["filename", "task_id", "label", "symbol", "symbol_parsed"]].head())

    #qui contiamo quante volte compare ogni struttura di attributi
    #negli oggetti presenti nelle descrizioni simboliche.
    structure_counter = Counter()

    for name, short, long in SPLITS:
        for symbol in dfs[name]["symbol_parsed"]:
            for position, objects in symbol.items():
                for obj in objects:
                    structure_counter[tuple(sorted(obj.keys()))] += 1

    print("Different object structures found:")
    for structure, count in structure_counter.items():
        print(f"{count:4d} -> {structure}")

    #qui andiamo a estrarre tutte le descrizioni simboliche,
    #dopodiché, utilizzando la funzione di prima, andiamo a
    #estrarre uno a uno gli oggetti con la loro posizione
    for name, short, long in SPLITS:

        #reset dei contatori prima di analizzare ogni set
        shape_counter = Counter()
        color_counter = Counter()
        size_counter = Counter()
        position_counter = Counter()

        for symbol in dfs[name]["symbol_parsed"]:
            for position, obj in iter_objects(symbol):
                position_counter[position] += 1

                if "shape" in obj:
                    shape_counter[obj["shape"]] += 1

                if "color" in obj:
                    color_counter[obj["color"]] += 1

                if "size" in obj:
                    size_counter[obj["size"]] += 1

        print(f"======={short.upper()}SET=======")
        print("Shape counts:", dict(shape_counter))
        print("Color counts:", dict(color_counter))
        print("Size counts:", dict(size_counter))
        print("Position counts:", dict(position_counter))

        fig, axes = plt.subplots(
            2,
            2,
            figsize=(12, 8),
        )

        axes[0, 0].bar(
            shape_counter.keys(),
            shape_counter.values(),
        )
        axes[0, 0].set_title("Shape distribution")
        axes[0, 0].tick_params(
            axis="x",
            rotation=30,
        )

        axes[0, 1].bar(
            color_counter.keys(),
            color_counter.values(),
        )
        axes[0, 1].set_title("Color distribution")
        axes[0, 1].tick_params(
            axis="x",
            rotation=30,
        )

        axes[1, 0].bar(
            size_counter.keys(),
            size_counter.values(),
        )
        axes[1, 0].set_title("Size distribution")

        axes[1, 1].bar(
            position_counter.keys(),
            position_counter.values(),
        )
        axes[1, 1].set_title("Position distribution")
        axes[1, 1].tick_params(
            axis="x",
            rotation=45,
        )

        plt.tight_layout()

        save_figure(plots_dir / f"object_properties_{name}.png")

    #andiamo a contare il numero di oggetti per ciascuna entrata:
    #otteniamo alcune statistiche, ad esempio il task col maggior numero di oggetti
    for name, short, long in SPLITS:
        print(f"======={short.upper()}=======")
        dfs[name]["num_objects"] = dfs[name]["symbol_parsed"].apply(count_objects)
        print(dfs[name]["num_objects"].describe())

    for name, short, long in SPLITS:

        object_counts = dfs[name]["num_objects"].value_counts().sort_index()

        ax = object_counts.plot(
            kind="bar",
            figsize=(7, 4),
            title=f"Number of objects per image - {short}",
        )

        ax.set_xlabel("Number of objects")
        ax.set_ylabel("Number of images")

        plt.tight_layout()

        save_figure(plots_dir / f"object_count_{name}.png")

    #otteniamo il dizionario dei concetti per ogni immagine di training
    concepts = dfs["train"]["symbol_parsed"].apply(extract_concepts)

    #li uniamo in una lista di dizionari, e facciamo diventare le chiavi dizionari
    #delle colonne di un dataframe
    concept_df = pd.DataFrame(concepts.tolist())

    #a questo affianchiamo le colonne ottenute dal dataframe, accanto a quelle originali.
    df_concepts = pd.concat(
        [
            dfs["train"][["filename", "task_id", "label"]].reset_index(drop=True),
            concept_df.reset_index(drop=True),
        ],
        axis=1,
    )

    print(df_concepts.head(200).to_string(max_rows=40))

    #accedo al dataframe di train e prendo la prima riga (prima immagine)
    sample = dfs["train"].iloc[0]

    img_path = dirs["train"] / sample["filename"]
    img = Image.open(img_path)

    print("Image path:", img_path)
    print("Image size:", img.size)
    print("Task:", sample["task_id"])
    print("Label:", sample["label"])
    print("Symbol:", sample["symbol"])

    #plottiamo task, label e immagine
    plt.figure(figsize=(4, 4))
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"Task {sample.task_id} | Label {sample.label}")
    save_figure(plots_dir / "first_sample.png", dpi=150)

    def show_task_examples(df, task_id, n=6, seed=123):
        subset = df[df["task_id"] == task_id]
        samples = subset.sample(n=min(n, len(subset)), random_state=seed)

        fig, axes = plt.subplots(2, 3, figsize=(10, 7))
        axes = axes.ravel()

        for ax in axes:
            ax.axis("off")

        for ax, (_, row) in zip(axes, samples.iterrows()):
            img = Image.open(dirs["train"] / row["filename"])
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(f"Task {row.task_id} | y={row.label}")

        fig.suptitle(f"Task {task_id}: {task_names[task_id]}")
        plt.tight_layout()

        fig.savefig(
            plots_dir / f"task_{task_id}_examples.png",
            dpi=150,
            bbox_inches="tight"
        )
        plt.close(fig)
        #salva l'immagine e chiude la figura

    #plottiamo e salviamo alcuni esempi per i task selezionati
    for task_id in EXAMPLE_TASKS[level]:
        show_task_examples(dfs["train"], task_id)

    #piccolo riassunto finale.
    task_overview = task_labels["train"].copy()
    task_overview["task_name"] = task_overview.index.map(task_names)

    print(
        task_overview[
            ["task_name", "total", "positives", "negatives", "positive_ratio"]
        ].to_string()
    )

    print(f"\nGrafici salvati in: {plots_dir}")


#KANDY-BONGARD
def eda_kandy_bongard():

    print(f"\n{'=' * 70}\nKANDY-BONGARD\n{'=' * 70}")

    plots_dir = PLOTS_DIR / "kandy_bongard"
    plots_dir.mkdir(parents=True, exist_ok=True)

    #controlliamo la struttura del dataset KANDY-Bongard
    DATASET_ROOT = PROJECT_ROOT / "data"

    #individuiamo la cartella contenente le tre rappresentazioni
    dataset_dirs = [
        p.parent for p in DATASET_ROOT.rglob("foundalis_100")
        if all((p.parent / folder).is_dir()
               for folder in ["foundalis_100", "foundalis_224", "grid"])
    ]

    if not dataset_dirs:
        raise FileNotFoundError("Cartella del dataset KANDY-Bongard non trovata.")

    if len(dataset_dirs) > 1:
        raise RuntimeError("Trovate più cartelle del dataset. Specificare il percorso.")

    dataset_path = dataset_dirs[0]

    print("Dataset:", dataset_path)

    #analizziamo le tre rappresentazioni
    for folder in ["foundalis_100", "foundalis_224", "grid"]:

        images = sorted((dataset_path / folder).glob("*.png"))

        easy = [img for img in images if img.stem.startswith("easy-")]
        hard = [img for img in images if img.stem.startswith("hard-")]

        dimensions = Counter()

        for image_path in images:
            with Image.open(image_path) as img:
                dimensions[img.size] += 1

        print(f"\n{folder}")
        print(f"Easy: {len(easy)}")
        print(f"Hard: {len(hard)}")
        print(f"Totale: {len(images)}")
        print(f"Dimensioni: {dict(dimensions)}")

    #visualizziamo alcuni esempi nelle tre rappresentazioni
    representations = ["foundalis_100", "foundalis_224", "grid"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 12))

    for row, level in enumerate(["easy", "hard"]):
        for col, representation in enumerate(representations):

            image_path = dataset_path / representation / f"{level}-0.png"

            img = Image.open(image_path)

            axes[row, col].imshow(img)
            axes[row, col].set_title(f"{level.upper()} - {representation}")
            axes[row, col].axis("off")

    plt.tight_layout()
    save_figure(plots_dir / "representations.png", dpi=150)

    #ricerchiamo le immagini originali KANDY utilizzate nei problemi Bongard
    #costruiamo un indice delle immagini originali tramite hash
    original_images = {}

    for dataset in ["easy", "hard"]:
        for split in ["train", "val", "test"]:

            split_dir = PROJECT_ROOT / "data" / dataset / "samples" / "sets" / split
            csv_path = split_dir / "annotations.csv"

            if not csv_path.exists():
                print(f"Attenzione: {csv_path} non trovato")
                continue

            annotations = pd.read_csv(csv_path)

            for _, row in annotations.iterrows():

                image_path = split_dir / row["filename"]

                if not image_path.exists():
                    continue

                with Image.open(image_path) as img:
                    img = img.convert("RGB")

                    if img.size != (224, 224):
                        continue

                    image_hash = hashlib.sha256(img.tobytes()).hexdigest()

                record = {
                    "dataset": dataset,
                    "split": split,
                    "filename": row["filename"],
                    "task_id": row["task_id"],
                    "label": row["label"],
                    "symbol": row["symbol"]
                }

                original_images.setdefault(image_hash, []).append(record)

    print(f"Immagini originali indicizzate: {sum(len(v) for v in original_images.values())}")

    #definiamo le coordinate dei 12 riquadri nella rappresentazione Foundalis 224
    x_positions = {
        "positive": [13, 259],
        "negative": [669, 915]
    }

    y_positions = [11, 253, 495]

    #cerchiamo le immagini originali di ogni problema
    matches = []

    for level, n_tasks in [("easy", 20), ("hard", 18)]:

        for problem_id in range(n_tasks):

            image_path = dataset_path / "foundalis_224" / f"{level}-{problem_id}.png"

            with Image.open(image_path) as board:
                board = board.convert("RGB")

                for side, x_values in x_positions.items():

                    for y in y_positions:
                        for x in x_values:

                            crop = board.crop((x, y, x + 224, y + 224))
                            image_hash = hashlib.sha256(crop.tobytes()).hexdigest()

                            found = original_images.get(image_hash, [])

                            matches.append({
                                "problema": f"{level}-{problem_id}",
                                "lato": side,
                                "file_originale": [
                                    m["filename"] for m in found
                                ],
                                "dataset_originale": [
                                    m["dataset"] for m in found
                                ],
                                "split_originale": [
                                    m["split"] for m in found
                                ],
                                "task_id_originale": [
                                    m["task_id"] for m in found
                                ],
                                "label_originale": [
                                    m["label"] for m in found
                                ],
                                "symbol": [
                                    m["symbol"] for m in found
                                ],
                                "match_esatto": len(found) > 0,
                                "label_coerente": (
                                    len(found) > 0 and
                                    all(
                                        int(m["label"]) == (1 if side == "positive" else 0)
                                        for m in found
                                    )
                                )
                            })

    #creiamo un dataframe con i risultati
    matches_df = pd.DataFrame(matches)

    print("\nRISULTATI DEL MATCHING")
    print(f"Riquadri analizzati: {len(matches_df)}")
    print(f"Corrispondenze esatte: {matches_df['match_esatto'].sum()}")
    print(f"Immagini non individuate: {(~matches_df['match_esatto']).sum()}")

    print(matches_df.head(24).to_string(max_colwidth=40))

    matches_df.to_csv(plots_dir / "matching_originali.csv", index=False)

    #ricostruiamo i fondali foundalis_100 utilizzando direttamente il test set di KANDY
    #definiamo la cartella di destinazione
    output_root = dataset_path / "foundalis_224" / "decomp"

    #ricreiamo la cartella da zero
    if output_root.exists():
        shutil.rmtree(output_root)

    output_root.mkdir(parents=True, exist_ok=True)

    #analizziamo Easy e Hard
    created = 0

    for level, n_tasks in [("easy", 20), ("hard", 18)]:

        test_dir = PROJECT_ROOT / "data" / level / "samples" / "sets" / "test"
        annotations = pd.read_csv(test_dir / "annotations.csv")

        #selezioniamo gli esempi per ciascun task
        for task_id in range(n_tasks):

            task = annotations[annotations["task_id"] == task_id]

            positive = task[task["label"] == 1].head(6)
            negative = task[task["label"] == 0].head(6)

            #creiamo la cartella del fondale
            problem_name = f"{level}-{task_id}"
            problem_dir = output_root / problem_name
            problem_dir.mkdir(parents=True, exist_ok=True)

            #copiamo il fondale originale
            board_path = dataset_path / "foundalis_224" / f"{problem_name}.png"
            shutil.copy2(board_path, problem_dir / "grid_originale.png")

            #copiamo i sei esempi positivi e negativi
            for side, samples in [("positive", positive), ("negative", negative)]:

                for i, (_, row) in enumerate(samples.iterrows(), start=1):

                    source = test_dir / row["filename"]
                    destination = problem_dir / f"{side}_{i:02d}{source.suffix}"

                    shutil.copy2(source, destination)

            print(f"{problem_name}: {len(positive)} positivi, {len(negative)} negativi")
            created += 1

    print(f"\nCartelle create: {created}")
    print(f"Percorso: {output_root}")


#BONGARD-RWR+
def eda_rwr_plus():

    print(f"\n{'=' * 70}\nBONGARD-RWR+\n{'=' * 70}")

    plots_dir = PLOTS_DIR / "bongard_rwr_plus"
    plots_dir.mkdir(parents=True, exist_ok=True)

    #il download si fa con: python -m sketchbook download-data --only rwr_plus
    #controlliamo la struttura del dataset Bongard-RWR+
    rwr_root = PROJECT_ROOT / "data" / "bongard-rwr-plus"

    if not rwr_root.exists():
        raise FileNotFoundError(f"Dataset non trovato: {rwr_root}")

    #analizziamo le cartelle e il numero di file
    print("Cartella dataset:", rwr_root)

    for folder in ["images", "lefts", "rights", "wholes"]:

        folder_path = rwr_root / folder

        if folder_path.exists():
            files = [f for f in folder_path.rglob("*") if f.is_file()]

            extensions = Counter(f.suffix.lower() for f in files)

            print(f"\n{folder}")
            print(f"File totali: {len(files)}")
            print(f"Estensioni: {dict(extensions)}")
        else:
            print(f"\nCartella {folder} non trovata")

    #carichiamo i metadati
    metadata_path = rwr_root / "dataset.json"

    if not metadata_path.exists():
        raise FileNotFoundError("File dataset.json non trovato")

    with open(metadata_path, "r", encoding="utf-8") as f:
        rwr_data = json.load(f)

    #verifichiamo la struttura del file JSON
    print("\nSTRUTTURA METADATI")
    print("Tipo:", type(rwr_data).__name__)

    if isinstance(rwr_data, list):
        rwr_records = rwr_data

    elif isinstance(rwr_data, dict):
        print("Chiavi principali:", list(rwr_data.keys()))

        rwr_records = None

        for key in ["problems", "data", "instances", "records"]:
            if isinstance(rwr_data.get(key), list):
                rwr_records = rwr_data[key]
                print("Lista dei problemi:", key)
                break

        if rwr_records is None:
            rwr_records = list(rwr_data.values())

    else:
        raise ValueError("Struttura JSON non riconosciuta")

    print("\nNumero di record:", len(rwr_records))

    #esaminiamo il primo problema
    if rwr_records:
        sample = rwr_records[0]

        print("\nPRIMO PROBLEMA")
        for key, value in sample.items():

            if isinstance(value, list):
                print(f"{key}: {len(value)} elementi")
                print("Esempio:", value[:2])
            else:
                print(f"{key}: {value}")

    #analizziamo la distribuzione dei concetti e dei problemi
    rwr_df = pd.DataFrame(rwr_records)

    #analizziamo gli identificativi
    print("PROBLEMI")
    print(f"Numero di problemi: {len(rwr_df)}")
    print(f"ID distinti: {rwr_df['id'].nunique()}")
    print(f"ID duplicati: {rwr_df['id'].duplicated().sum()}")
    print(f"ID minimo: {rwr_df['id'].min()}")
    print(f"ID massimo: {rwr_df['id'].max()}")

    #analizziamo la distribuzione dei gruppi concettuali
    print("\nGRUPPI CONCETTUALI")
    print(rwr_df["concept_group"].value_counts().to_frame("Problemi"))

    #analizziamo le coppie di concetti
    concept_pairs = (
        rwr_df.groupby(
            ["concept_group", "left_concept", "right_concept"]
        )
        .size()
        .reset_index(name="numero_problemi")
        .sort_values(["concept_group", "left_concept"])
    )

    print("\nCOPPIE DI CONCETTI")
    print(f"Coppie distinte: {len(concept_pairs)}")
    print(concept_pairs.to_string(max_rows=60, max_colwidth=50))

    #analizziamo la diversità
    print("\nDIVERSITY")
    print(rwr_df["diversity"].describe().to_frame())

    #verifichiamo i riferimenti alle immagini originali
    image_references = []

    for record in rwr_records:
        image_references.extend(record["left_images"])
        image_references.extend(record["right_images"])

    image_refs = Counter(image_references)

    #verifichiamo i file esistenti e quelli mancanti
    missing_images = [
        path for path in image_refs
        if not (rwr_root / path).is_file()
    ]

    stored_images = list((rwr_root / "images").glob("*.jpg"))
    referenced_images = set(image_references)

    print("\nINTEGRITÀ DELLE IMMAGINI")
    print(f"Riferimenti complessivi: {sum(image_refs.values())}")
    print(f"Immagini individuali distinte referenziate: {len(referenced_images)}")
    print(f"File individuali presenti: {len(stored_images)}")
    print(f"File individuali mancanti: {len(missing_images)}")

    #verifichiamo anche le immagini aggregate
    composite_paths = []

    for record in rwr_records:
        composite_paths.extend([
            record["left_side_image"],
            record["right_side_image"],
            record["whole_image"]
        ])

    missing_composites = [
        path for path in composite_paths
        if not (rwr_root / path).is_file()
    ]

    print(f"Composizioni referenziate: {len(composite_paths)}")
    print(f"Composizioni mancanti: {len(missing_composites)}")

    #visualizziamo un problema Bongard completo e le immagini che lo compongono
    record_idx = 0
    record = rwr_records[record_idx]

    #mostriamo le informazioni del problema
    print(f"ID: {record['id']}")
    print(f"Gruppo: {record['concept_group']}")
    print(f"Sinistra: {record['left_concept']}")
    print(f"Destra: {record['right_concept']}")
    print(f"Diversity: {record['diversity']}")

    #visualizziamo le tre rappresentazioni aggregate
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    for ax, key, title in zip(
        axes,
        ["whole_image", "left_side_image", "right_side_image"],
        ["Problema completo", "Lato sinistro", "Lato destro"]
    ):
        img = Image.open(rwr_root / record[key])
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    save_figure(plots_dir / "problema_esempio_aggregate.png", dpi=150)

    #visualizziamo le sei immagini di contesto e l'immagine di test
    fig, axes = plt.subplots(2, 7, figsize=(18, 6))

    for row, side in enumerate(["left", "right"]):

        images = record[f"{side}_images"]

        for i, image_path in enumerate(images):

            img = Image.open(rwr_root / image_path)

            axes[row, i].imshow(img)

            #le prime sei immagini costituiscono il contesto
            if i < 6:
                axes[row, i].set_title(f"Contesto {i+1}")
            else:
                axes[row, i].set_title("Test")

            axes[row, i].axis("off")

        axes[row, 0].set_ylabel(
            f"{side.upper()}\n{record[f'{side}_concept']}",
            fontsize=11
        )

    plt.tight_layout()
    save_figure(plots_dir / "problema_esempio_contesto.png", dpi=150)

    #analizziamo la distribuzione della diversity
    rwr_df["diversity"] = pd.to_numeric(rwr_df["diversity"], errors="coerce")

    #statistiche generali
    print("DIVERSITY GENERALE")
    print(rwr_df["diversity"].describe().to_frame())

    #statistiche per gruppo concettuale
    print("\nDIVERSITY PER GRUPPO CONCETTUALE")

    diversity_group = rwr_df.groupby("concept_group")["diversity"].agg(
        ["count", "mean", "std", "min", "median", "max", "nunique"]
    ).sort_values("mean", ascending=False)

    print(diversity_group.round(3))

    #statistiche per coppia di concetti
    print("\nDIVERSITY PER COPPIA DI CONCETTI")

    diversity_pair = rwr_df.groupby(
        ["concept_group", "left_concept", "right_concept"]
    )["diversity"].agg(
        ["count", "mean", "std", "min", "max", "nunique"]
    ).sort_values("mean", ascending=False)

    print(diversity_pair.round(3).to_string(max_rows=40))

    #visualizziamo la distribuzione per gruppo
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    rwr_df.boxplot(
        column="diversity",
        by="concept_group",
        ax=axes[0],
        rot=45
    )

    axes[0].set_title("Diversity per gruppo concettuale")
    axes[0].set_xlabel("Concept group")
    axes[0].set_ylabel("Diversity")

    axes[1].hist(rwr_df["diversity"].dropna(), bins=25)
    axes[1].set_title("Distribuzione generale della diversity")
    axes[1].set_xlabel("Diversity")
    axes[1].set_ylabel("Numero di problemi")

    plt.suptitle("")
    plt.tight_layout()
    save_figure(plots_dir / "diversity.png", dpi=150)

    print(f"\nGrafici salvati in: {plots_dir}")


def run(only=None):

    steps = {
        "easy": lambda: eda_kandy("easy"),
        "hard": lambda: eda_kandy("hard"),
        "kandy_bongard": eda_kandy_bongard,
        "rwr_plus": eda_rwr_plus
    }

    wanted = only or list(steps)

    for name in wanted:

        if name not in steps:
            raise ValueError(f"Sezione sconosciuta: {name}. Disponibili: {list(steps)}")

        steps[name]()
