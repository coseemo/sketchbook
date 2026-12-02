#metriche del Test 1 (induzione della regola): tabelle e grafici salvati in <experiments_dir>/test1_comparison
#richiede i file review_<modello>_1.jsonl creati con tools/review_vlm_app.py
#il codice proviene dal notebook 1_3-BASELINES; i nomi dei due modelli del confronto diretto non sono più fissi
import json
import re
from pathlib import Path

import matplotlib

#backend senza display: i grafici vengono solo salvati su file
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import show, review_file as _review_file


def run(experiments_dir, labels, pair):
    #labels: dizionario chiave_modello -> etichetta, pair: (chiave_a, chiave_b) per il confronto diretto

    EXPERIMENTS_DIR = Path(experiments_dir)
    PAIR = tuple(pair) if pair else (None, None)

    #nomi brevi dei due modelli usati nelle etichette del confronto diretto
    NAME_A = labels.get(PAIR[0], str(PAIR[0]))
    NAME_B = labels.get(PAIR[1], str(PAIR[1]))

    def review_file(model_key, test_number):
        return _review_file(EXPERIMENTS_DIR, model_key, test_number)

    #METRICHE COMPARATIVE PRIMO TEST: QWEN E GEMMA

    #configurazione
    MODEL_LABELS = dict(labels)

    #se necessario, indicare il percorso completo dei JSONL dei risultati
    RUN_FILES = {model_key: None for model_key in MODEL_LABELS}

    #cartella dei risultati dei modelli (results/vlm_preliminary)
    #nota: non ridefiniamo RESULTS_DIR, che resta la cartella results del progetto
    VLM_DIR = Path(EXPERIMENTS_DIR)

    if not VLM_DIR.is_dir():
        raise FileNotFoundError(f"Cartella risultati non trovata: {VLM_DIR}")


    #percorsi dei file di revisione
    #review_<modello>_1.jsonl, creati con tools/review_vlm_app.py
    REVIEW_FILES = {
        model_key: review_file(model_key, 1)
        for model_key in MODEL_LABELS
    }

    #cartella in cui salveremo tabelle e grafici
    OUTPUT_DIR = VLM_DIR / "test1_comparison"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


    #lettura jsonl
    def leggi_jsonl(path):
        records = []

        with Path(path).open("r", encoding="utf-8") as file:
            for numero, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"JSON non valido in {Path(path).name}, riga {numero}: {exc}"
                    )

        return records


    #normalizzazione dei valori
    def normalizza(value):
        return str(value or "").strip().lower()


    def path_key(value):
        return str(Path(str(value)).expanduser().resolve())


    #controlliamo i file delle revisioni
    for model_key, path in REVIEW_FILES.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"File di revisione non trovato per {model_key}: {path}\n"
                "Crealo con: python tools/review_vlm_app.py "
                "<JSONL del Test 1 di questo modello>"
            )


    #carichiamo le revisioni separatamente per modello
    revisioni = {}

    for model_key, path in REVIEW_FILES.items():
        records = leggi_jsonl(path)

        revisioni[model_key] = pd.DataFrame(records)

        print(
            f"{MODEL_LABELS[model_key]}: "
            f"{len(records)} annotazioni caricate da {path}"
        )


    #individuazione dei file dei risultati
    def trova_run(model_key):
        explicit = RUN_FILES.get(model_key)

        if explicit is not None:
            path = Path(explicit).expanduser().resolve()

            if not path.is_file():
                raise FileNotFoundError(path)

            return path

        model_dir = VLM_DIR / model_key

        if not model_dir.is_dir():
            raise FileNotFoundError(
                f"Cartella dei risultati non trovata: {model_dir}"
            )

        candidates = list(
            model_dir.rglob("test_1_rule_induction*.jsonl")
        )

        if not candidates:
            raise FileNotFoundError(
                f"Nessun JSONL del Test 1 trovato in {model_dir}"
            )

        #recuperiamo i percorsi dei risultati annotati
        review_df = revisioni[model_key]

        reviewed_sources = set()

        if "source_jsonl" in review_df.columns:
            reviewed_sources = {
                str(value).strip()
                for value in review_df["source_jsonl"].dropna()
            }

        #cerchiamo il file indicato nelle annotazioni
        matched = []

        for candidate in candidates:
            candidate_path = path_key(candidate)

            candidate_names = {
                candidate.name,
                candidate_path
            }

            if any(
                source in candidate_names or Path(source).name == candidate.name
                for source in reviewed_sources
            ):
                matched.append(candidate.resolve())

        matched = list(set(matched))

        if len(matched) == 1:
            return matched[0]

        preferred = [
            path for path in candidates
            if path.name == "test_1_rule_induction.jsonl"
        ]

        if len(preferred) == 1:
            return preferred[0].resolve()

        if len(candidates) == 1:
            return candidates[0].resolve()

        raise RuntimeError(
            f"Ho trovato più JSONL per {model_key} e non riesco "
            "a individuare con certezza quello revisionato.\n"
            "Imposta RUN_FILES con il percorso del risultato corretto:\n" +
            "\n".join(str(p) for p in candidates)
        )


    run_paths = {
        model: trova_run(model)
        for model in MODEL_LABELS
    }


    #carichiamo i risultati
    runs = {}

    for model_key, path in run_paths.items():
        records = leggi_jsonl(path)

        #controlliamo che il modello registrato sia quello atteso
        models_found = {
            normalizza(record.get("model"))
            for record in records
        }

        if model_key not in models_found:
            raise ValueError(
                f"Il file {path.name} non contiene risultati "
                f"registrati come {model_key}. Modelli trovati: {models_found}"
            )

        runs[model_key] = records

        print(
            f"\n{MODEL_LABELS[model_key]}: "
            f"{len(records)} record caricati"
        )
        print("File:", path)


    #unifichiamo i giudizi
    ASSESSMENTS = {
        "correct": "correct",
        "corretta": "correct",
        "partial": "partial",
        "parzialmente corretta": "partial",
        "incorrect": "incorrect",
        "sbagliata": "incorrect"
    }


    #ricerca della revisione associata a un problema e a un lato
    def cerca_revisione(model_key, source_path, dataset, problem_id, side):

        df = revisioni[model_key]

        campi_obbligatori = [
            "dataset", "problem_id", "side", "assessment"
        ]

        mancanti = [
            col for col in campi_obbligatori
            if col not in df.columns
        ]

        if mancanti:
            raise ValueError(
                f"Nel file {REVIEW_FILES[model_key].name} "
                f"mancano questi campi: {mancanti}"
            )

        matches = df[
            (df["dataset"].apply(normalizza) == normalizza(dataset)) &
            (df["problem_id"].apply(normalizza) == normalizza(problem_id)) &
            (df["side"].apply(normalizza) == normalizza(side))
        ].copy()

        if matches.empty:
            return {}

        #prima proviamo a identificare il JSONL esatto
        if "source_jsonl" in matches.columns:
            exact = matches[
                matches["source_jsonl"].apply(
                    lambda x: path_key(x) == path_key(source_path)
                )
            ]

            if not exact.empty:
                matches = exact
            else:
                #fallback sul nome del file
                same_name = matches[
                    matches["source_jsonl"].apply(
                        lambda x: Path(str(x)).name == Path(source_path).name
                    )
                ]

                if not same_name.empty:
                    matches = same_name

        #se esistono più annotazioni, manteniamo l'ultima
        if "updated_at" in matches.columns:
            matches = matches.sort_values("updated_at")

        return matches.iloc[-1].to_dict()


    #recuperiamo la regola di riferimento
    def inverti_concetto(concept):
        concept = str(concept or "").strip()

        for old, new in [
            ("Presenza di ", "Assenza di "),
            ("Presenza ", "Assenza "),
            ("presenza di ", "assenza di "),
            ("presenza ", "assenza "),
            ("Presence of ", "Absence of "),
            ("Presence ", "Absence "),
            ("presence of ", "absence of "),
            ("presence ", "absence ")
        ]:
            if concept.startswith(old):
                return new + concept[len(old):]

        return f"Assenza del concetto: {concept}" if concept else ""


    def regola_riferimento(record, side):
        reference = record.get("reference") or {}
        dataset = normalizza(record.get("dataset"))

        if isinstance(reference, dict):

            #se sono già presenti entrambe le regole
            left = reference.get("left_rule") or reference.get("left_concept")
            right = reference.get("right_rule") or reference.get("right_concept")

            if left or right:
                return str(left if side == "left" else right or "").strip()

            #struttura usata per KANDY
            concept = str(reference.get("concept", "")).strip()

            if concept:
                positive = normalizza(reference.get("positive_side", "left"))

                if side == positive:
                    return concept

                return inverti_concetto(concept)

        #struttura di fallback per RWR+
        key = "left_concept" if side == "left" else "right_concept"

        return str(reference.get(key, "")).strip()


    #recuperiamo la regola prodotta dal modello
    def regola_modello(record, side):
        parsed = record.get("parsed_response") or {}

        if isinstance(parsed, dict):
            value = parsed.get(f"{side}_rule")

            if value:
                return str(value).strip()

        raw = str(record.get("raw_response") or "")

        pattern = rf"(?im)^\s*{side.upper()}_RULE\s*:\s*(.*?)\s*$"
        match = re.search(pattern, raw)

        return match.group(1).strip() if match else ""


    #costruiamo il dataset delle revisioni
    rows = []

    for model_key, records in runs.items():

        source_path = run_paths[model_key]

        for record in records:

            dataset = record.get("dataset", "")
            problem_id = record.get("problem_id", "")

            for side in ["left", "right"]:

                annotation = cerca_revisione(
                    model_key,
                    source_path,
                    dataset,
                    problem_id,
                    side
                )

                assessment = ASSESSMENTS.get(
                    normalizza(annotation.get("assessment")),
                    "not_reviewed"
                )

                reference_rule = (
                    annotation.get("reference_rule")
                    or regola_riferimento(record, side)
                )

                model_rule = (
                    annotation.get("model_rule")
                    or regola_modello(record, side)
                )

                rows.append({
                    "model": model_key,
                    "model_label": MODEL_LABELS[model_key],
                    "dataset": dataset,
                    "problem_id": problem_id,
                    "side": side,
                    "assessment": assessment,
                    "reference_rule": reference_rule,
                    "model_rule": model_rule,
                    "notes": annotation.get("notes", ""),
                    "status": record.get("status", ""),
                    "elapsed_seconds": record.get("elapsed_seconds"),
                    "raw_response": record.get("raw_response", ""),
                    "source_jsonl": str(source_path)
                })


    dettaglio = pd.DataFrame(rows)

    if dettaglio.empty:
        raise ValueError("Non sono stati costruiti record da analizzare.")


    #assegniamo un punteggio numerico ai giudizi
    dettaglio["score"] = dettaglio["assessment"].map({
        "correct": 1.0,
        "partial": 0.5,
        "incorrect": 0.0
    })


    #riepilogo semantico delle singole regole
    def riepilogo_semantico(df, gruppi):

        output = []

        categorie = ["correct", "partial", "incorrect"]

        for keys, frame in df.groupby(gruppi, dropna=False):

            if not isinstance(keys, tuple):
                keys = (keys,)

            valutate = frame[
                frame["assessment"].isin(categorie)
            ]

            n_totali = len(frame)
            n_valutate = len(valutate)

            counts = valutate["assessment"].value_counts()

            row = dict(zip(gruppi, keys))

            row.update({
                "regole_totali": n_totali,
                "regole_valutate": n_valutate,
                "copertura_%": round(
                    n_valutate / n_totali * 100, 1
                ) if n_totali else np.nan,
                "corrette": int(counts.get("correct", 0)),
                "parziali": int(counts.get("partial", 0)),
                "sbagliate": int(counts.get("incorrect", 0)),
                "corrette_%": round(
                    counts.get("correct", 0) / n_valutate * 100, 1
                ) if n_valutate else np.nan,
                "parziali_%": round(
                    counts.get("partial", 0) / n_valutate * 100, 1
                ) if n_valutate else np.nan,
                "sbagliate_%": round(
                    counts.get("incorrect", 0) / n_valutate * 100, 1
                ) if n_valutate else np.nan,
                "punteggio_medio": round(
                    valutate["score"].mean(), 3
                ) if n_valutate else np.nan
            })

            output.append(row)

        return pd.DataFrame(output)


    metriche_modello = riepilogo_semantico(
        dettaglio, ["model_label"]
    )

    metriche_dataset = riepilogo_semantico(
        dettaglio, ["model_label", "dataset"]
    )

    metriche_lato = riepilogo_semantico(
        dettaglio, ["model_label", "dataset", "side"]
    )


    #valutazione della coppia di regole per problema
    def valuta_problema(gruppo):

        giudizi = dict(zip(gruppo["side"], gruppo["assessment"]))

        left = giudizi.get("left", "not_reviewed")
        right = giudizi.get("right", "not_reviewed")

        if left not in ASSESSMENTS.values() or right not in ASSESSMENTS.values():
            return "incomplete"

        if left == "correct" and right == "correct":
            return "fully_correct"

        if "incorrect" in [left, right]:
            return "incorrect"

        return "partially_correct"


    problemi_rows = []

    for (model, label, dataset, problem_id), gruppo in dettaglio.groupby(
        ["model", "model_label", "dataset", "problem_id"],
        dropna=False
    ):
        problemi_rows.append({
            "model": model,
            "model_label": label,
            "dataset": dataset,
            "problem_id": problem_id,
            "problem_assessment": valuta_problema(gruppo)
        })

    problemi = pd.DataFrame(problemi_rows)


    #riepilogo della correttezza delle coppie
    def riepilogo_problemi(df):

        rows = []

        categorie = [
            "fully_correct",
            "partially_correct",
            "incorrect"
        ]

        for (model, dataset), frame in df.groupby(
            ["model_label", "dataset"], dropna=False
        ):

            valutati = frame[
                frame["problem_assessment"].isin(categorie)
            ]

            counts = valutati["problem_assessment"].value_counts()
            n = len(valutati)

            rows.append({
                "model": model,
                "dataset": dataset,
                "problemi_totali": len(frame),
                "problemi_valutati": n,
                "incompleti": int(
                    frame["problem_assessment"].eq("incomplete").sum()
                ),
                "entrambi_corretti": int(counts.get("fully_correct", 0)),
                "parzialmente_corretti": int(counts.get("partially_correct", 0)),
                "almeno_una_sbagliata": int(counts.get("incorrect", 0)),
                "entrambi_corretti_%": round(
                    counts.get("fully_correct", 0) / n * 100, 1
                ) if n else np.nan,
                "parzialmente_corretti_%": round(
                    counts.get("partially_correct", 0) / n * 100, 1
                ) if n else np.nan,
                "almeno_una_sbagliata_%": round(
                    counts.get("incorrect", 0) / n * 100, 1
                ) if n else np.nan
            })

        return pd.DataFrame(rows)


    metriche_problemi = riepilogo_problemi(problemi)


    #metriche tecniche e tempi
    tecniche = []

    for model_key, records in runs.items():

        frame = pd.DataFrame(records)

        for dataset, gruppo in frame.groupby("dataset", dropna=False):

            elapsed = pd.to_numeric(
                gruppo["elapsed_seconds"], errors="coerce"
            )

            validi = int(gruppo["status"].eq("valid_output").sum())
            n = len(gruppo)

            completion = gruppo["usage"].apply(
                lambda x: x.get("completion_tokens")
                if isinstance(x, dict) else np.nan
            )

            timings = gruppo["timings"].apply(
                lambda x: x.get("predicted_per_second")
                if isinstance(x, dict) else np.nan
            )

            tecniche.append({
                "model": MODEL_LABELS[model_key],
                "dataset": dataset,
                "record": n,
                "output_validi_%": round(validi / n * 100, 1) if n else np.nan,
                "tempo_medio_s": round(elapsed.mean(), 2),
                "tempo_mediano_s": round(elapsed.median(), 2),
                "tempo_totale_min": round(elapsed.sum() / 60, 2),
                "completion_token_medi": round(
                    pd.to_numeric(completion, errors="coerce").mean(), 1
                ),
                "token_s_medi": round(
                    pd.to_numeric(timings, errors="coerce").mean(), 2
                )
            })

    metriche_tecniche = pd.DataFrame(tecniche)


    #confronto diretto sui problemi valutati da entrambi
    dettaglio_paired = dettaglio[
        dettaglio["assessment"].isin(["correct", "partial", "incorrect"])
    ].copy()

    paired = dettaglio_paired.pivot_table(
        index=["dataset", "problem_id", "side"],
        columns="model",
        values="score",
        aggfunc="last"
    ).reset_index()

    confronto_modelli = pd.DataFrame()

    if {PAIR[0], PAIR[1]}.issubset(paired.columns):

        valid_pairs = paired.dropna(
            subset=[PAIR[0], PAIR[1]]
        ).copy()

        valid_pairs["comparison"] = np.select(
            [
                valid_pairs[PAIR[0]] > valid_pairs[PAIR[1]],
                valid_pairs[PAIR[0]] < valid_pairs[PAIR[1]]
            ],
            [f"{NAME_A} migliore", f"{NAME_B} migliore"],
            default="Parità"
        )

        confronto_modelli = valid_pairs.copy()


    #visualizzazioni
    CATEGORIES = ["correct", "partial", "incorrect"]

    CATEGORY_LABELS = {
        "correct": "Corretta",
        "partial": "Parziale",
        "incorrect": "Sbagliata"
    }


    def tabella_percentuali(df, index_columns):

        frame = df[df["assessment"].isin(CATEGORIES)]

        if frame.empty:
            return pd.DataFrame()

        table = (
            frame.groupby(index_columns + ["assessment"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=CATEGORIES, fill_value=0)
        )

        table = table.div(
            table.sum(axis=1).replace(0, np.nan),
            axis=0
        ) * 100

        return table.rename(columns=CATEGORY_LABELS)


    def grafico_stacked(table, title, filename, figsize=(9, 5)):

        if table.empty:
            print(f"Grafico non prodotto: {title}")
            return

        fig, ax = plt.subplots(figsize=figsize)

        table.plot(
            kind="bar",
            stacked=True,
            ax=ax,
            width=0.7
        )

        ax.set_title(title)
        ax.set_ylabel("Percentuale delle regole valutate")
        ax.set_xlabel("")
        ax.set_ylim(0, 100)
        ax.legend(
            title="Valutazione",
            bbox_to_anchor=(1.02, 1),
            loc="upper left"
        )
        ax.tick_params(axis="x", rotation=0)

        fig.tight_layout()
        fig.savefig(
            OUTPUT_DIR / filename,
            dpi=180,
            bbox_inches="tight"
        )
        plt.close("all")
        plt.close(fig)


    #1 distribuzione complessiva dei giudizi
    overall_table = tabella_percentuali(
        dettaglio, ["model_label"]
    )

    grafico_stacked(
        overall_table,
        "Test 1 — Valutazione semantica complessiva",
        "01_valutazione_semantica_totale.png"
    )


    #2 confronto per dataset
    dataset_table = tabella_percentuali(
        dettaglio, ["model_label", "dataset"]
    )

    if not dataset_table.empty:
        dataset_table.index = [
            f"{model}\n{dataset}"
            for model, dataset in dataset_table.index
        ]

    grafico_stacked(
        dataset_table,
        "Test 1 — Valutazione semantica per dataset",
        "02_valutazione_semantica_dataset.png",
        figsize=(10, 6)
    )


    #3 correttezza complessiva della coppia di regole
    pair_categories = [
        "fully_correct",
        "partially_correct",
        "incorrect"
    ]

    pair_labels = {
        "fully_correct": "Entrambe corrette",
        "partially_correct": "Parzialmente corrette",
        "incorrect": "Almeno una sbagliata"
    }

    pair_table = (
        problemi[
            problemi["problem_assessment"].isin(pair_categories)
        ]
        .groupby(["model_label", "dataset", "problem_assessment"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=pair_categories, fill_value=0)
    )

    if not pair_table.empty:

        pair_table = pair_table.div(
            pair_table.sum(axis=1).replace(0, np.nan),
            axis=0
        ) * 100

        pair_table = pair_table.rename(columns=pair_labels)

        pair_table.index = [
            f"{model}\n{dataset}"
            for model, dataset in pair_table.index
        ]

    grafico_stacked(
        pair_table,
        "Test 1 — Correttezza della coppia di regole",
        "03_correttezza_coppia_regole.png",
        figsize=(10, 6)
    )


    #4 confronto dei tempi medi di inferenza
    if not metriche_tecniche.empty:

        time_table = metriche_tecniche.pivot(
            index="dataset",
            columns="model",
            values="tempo_medio_s"
        )

        fig, ax = plt.subplots(figsize=(8, 5))

        time_table.plot(
            kind="bar",
            ax=ax,
            width=0.7
        )

        ax.set_title("Test 1 — Tempo medio di inferenza")
        ax.set_ylabel("Secondi per problema")
        ax.set_xlabel("")
        ax.legend(title="Modello")
        ax.tick_params(axis="x", rotation=0)

        fig.tight_layout()
        fig.savefig(
            OUTPUT_DIR / "04_tempi_inferenza.png",
            dpi=180,
            bbox_inches="tight"
        )
        plt.close("all")
        plt.close(fig)


    #5 confronto diretto sui problemi comuni
    if not confronto_modelli.empty:

        counts = confronto_modelli["comparison"].value_counts()

        fig, ax = plt.subplots(figsize=(7, 4))

        counts.reindex(
            [f"{NAME_A} migliore", f"{NAME_B} migliore", "Parità"],
            fill_value=0
        ).plot(kind="bar", ax=ax)

        ax.set_title(f"Test 1 — Confronto diretto {NAME_A} / {NAME_B}")
        ax.set_ylabel("Numero di regole")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)

        fig.tight_layout()
        fig.savefig(
            OUTPUT_DIR / "05_confronto_diretto_modelli.png",
            dpi=180,
            bbox_inches="tight"
        )
        plt.close("all")
        plt.close(fig)


    #salvataggio delle tabelle
    dettaglio.to_csv(
        OUTPUT_DIR / "test1_revisioni_dettaglio.csv",
        index=False
    )

    metriche_modello.to_csv(
        OUTPUT_DIR / "test1_metriche_per_modello.csv",
        index=False
    )

    metriche_dataset.to_csv(
        OUTPUT_DIR / "test1_metriche_per_dataset.csv",
        index=False
    )

    metriche_lato.to_csv(
        OUTPUT_DIR / "test1_metriche_per_lato.csv",
        index=False
    )

    problemi.to_csv(
        OUTPUT_DIR / "test1_valutazione_problemi.csv",
        index=False
    )

    metriche_problemi.to_csv(
        OUTPUT_DIR / "test1_metriche_coppie.csv",
        index=False
    )

    metriche_tecniche.to_csv(
        OUTPUT_DIR / "test1_metriche_tecniche.csv",
        index=False
    )

    confronto_modelli.to_csv(
        OUTPUT_DIR / "test1_confronto_diretto.csv",
        index=False
    )


    #riepilogo finale
    print("\nMETRICHE SEMANTICHE PER MODELLO")
    show(metriche_modello)

    print("\nMETRICHE SEMANTICHE PER DATASET")
    show(metriche_dataset)

    print("\nMETRICHE SEMANTICHE PER LATO")
    show(metriche_lato)

    print("\nCORRETTEZZA DELLE COPPIE DI REGOLE")
    show(metriche_problemi)

    print("\nMETRICHE TECNICHE")
    show(metriche_tecniche)

    if not confronto_modelli.empty:
        print("\nCONFRONTO DIRETTO TRA I DUE MODELLI")
        show(confronto_modelli["comparison"].value_counts())

    print("\nFile salvati in:", OUTPUT_DIR)
