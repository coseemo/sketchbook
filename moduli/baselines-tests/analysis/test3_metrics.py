#metriche del Test 3 (generazione di 20 ipotesi): tabelle e grafici salvati in <experiments_dir>/test3_comparison
#richiede i file review_<modello>_3.jsonl creati con tools/review_vlm_app.py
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
from ..experiments.test3 import parse_test3_response


def run(experiments_dir, labels, pair):
    #labels: dizionario chiave_modello -> etichetta, pair: (chiave_a, chiave_b) per il confronto diretto

    EXPERIMENTS_DIR = Path(experiments_dir)
    PAIR = tuple(pair) if pair else (None, None)

    #nomi brevi dei due modelli usati nelle etichette del confronto diretto
    NAME_A = labels.get(PAIR[0], str(PAIR[0]))
    NAME_B = labels.get(PAIR[1], str(PAIR[1]))

    def review_file(model_key, test_number):
        return _review_file(EXPERIMENTS_DIR, model_key, test_number)

    #TEST 3 - RISULTATI



    #leggiamo i file jsonl
    def leggi_jsonl_vlm(path):

        records = []

        with Path(path).open("r", encoding="utf-8") as file:

            for numero, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                try:
                    records.append(json.loads(line))

                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"JSON non valido in {Path(path).name}, "
                        f"riga {numero}: {exc}"
                    )

        return records


    #carichiamo l'ultimo run disponibile per ciascun modello
    def carica_ultimi_run(test_name, file_prefix):

        #individuiamo la cartella principale dei risultati
        search_root = Path(EXPERIMENTS_DIR).expanduser()

        if not search_root.is_dir():
            raise FileNotFoundError(
                f"Cartella dei risultati non trovata: {search_root}"
            )

        #cerchiamo tutti i file del test richiesto
        candidates = list(
            search_root.rglob(f"{file_prefix}*.jsonl")
        )

        if not candidates:
            raise FileNotFoundError(
                f"Nessun file {file_prefix}*.jsonl trovato in "
                f"{search_root}"
            )

        #ordiniamo i file dal più recente al più vecchio
        candidates.sort(
            key=lambda path: path.stat().st_mtime,
            reverse=True
        )

        #conserviamo il run più recente per ciascun modello
        latest_by_model = {}

        for path in candidates:

            records = leggi_jsonl_vlm(path)

            for model in {
                str(record.get("model", "")).strip()
                for record in records
            }:

                if not model or model in latest_by_model:
                    continue

                model_records = []

                for record in records:

                    if str(record.get("model", "")).strip() != model:
                        continue

                    record_test = record.get("test")

                    #se il campo test esiste, deve corrispondere
                    if record_test not in (None, "", test_name):
                        continue

                    model_records.append(record)

                if model_records:
                    latest_by_model[model] = (
                        path,
                        model_records
                    )

        #uniamo i risultati selezionati
        loaded_records = []

        model_labels = dict(labels)

        for model, (path, records) in latest_by_model.items():

            for record in records:

                row = record.copy()

                #conserviamo il percorso per collegare le revisioni
                row["_source_jsonl"] = str(path.resolve())

                #aggiungiamo l'etichetta se non è già presente
                if not row.get("model_label"):
                    row["model_label"] = model_labels.get(
                        model,
                        model
                    )

                loaded_records.append(row)

            print(
                f"{model}: {len(records)} problemi caricati da {path}"
            )

        if not loaded_records:
            raise ValueError(
                f"Nessun risultato valido trovato per {test_name}."
            )

        return pd.DataFrame(loaded_records)


    print("Funzioni di caricamento Test 3 definite.")

    #normalizziamo i percorsi per collegare risultati e revisioni
    def path_key_test3(value):

        if not value:
            return ""

        try:
            return str(
                Path(str(value)).expanduser().resolve()
            )

        except Exception:
            return str(value)


    #normalizziamo i giudizi semantici
    def normalizza_assessment_test3(value):

        value = str(value or "").strip().lower()

        mapping = {

            "correct": "correct",
            "corretta": "correct",

            "partial": "partial",
            "parziale": "partial",
            "parzialmente corretta": "partial",

            "incorrect": "incorrect",
            "sbagliata": "incorrect",

            "uncertain": "uncertain",
            "non valutabile": "uncertain",

            "not_reviewed": "not_reviewed"
        }

        return mapping.get(value, "not_reviewed")


    #estraiamo le ipotesi dal record
    def estrai_hypotheses_test3(record):

        parsed = (
            record.get("parsed_response")
            or record.get("parsed")
        )

        if not isinstance(parsed, dict):

            raw = str(record.get("raw_response") or "")

            try:
                parsed = parse_test3_response(raw)

            except Exception:
                parsed = None

        if not isinstance(parsed, dict):
            return []

        hypotheses = parsed.get("hypotheses", [])

        if not isinstance(hypotheses, list):
            return []

        return [
            hypothesis
            for hypothesis in hypotheses
            if isinstance(hypothesis, dict)
        ][:20]


    #determiniamo Hit@K rispettando le revisioni mancanti
    def calcola_hit_test3(assessments, k, partial_allowed=False):

        relevant = (
            {"correct", "partial"}
            if partial_allowed
            else {"correct"}
        )

        reviewed = {
            "correct",
            "partial",
            "incorrect"
        }

        first_k = assessments[:k]

        #abbiamo già trovato un'ipotesi positiva
        if any(value in relevant for value in first_k):
            return 1.0

        #non è stata generata nessuna ipotesi
        if len(first_k) == 0:
            return 0.0

        #se tutte le posizioni disponibili sono state revisionate
        #possiamo concludere che non esiste un hit
        if all(value in reviewed for value in first_k):
            return 0.0

        #almeno una posizione è ancora da valutare
        return np.nan


    #calcoliamo MRR soltanto quando il rango è determinabile
    def calcola_mrr_test3(assessments):

        reviewed = {
            "correct",
            "partial",
            "incorrect"
        }

        first_correct = None

        for rank, assessment in enumerate(assessments, start=1):

            if assessment == "correct":
                first_correct = rank
                break

        #se non esiste una coppia corretta
        if first_correct is None:

            if all(value in reviewed for value in assessments):
                return 0.0

            return np.nan

        #una posizione precedente non revisionata potrebbe
        #contenere una coppia corretta con rango migliore
        previous = assessments[:first_correct - 1]

        if not all(value in reviewed for value in previous):
            return np.nan

        return 1 / first_correct


    #calcoliamo una percentuale senza divisioni per zero
    def percentuale_test3(n, d):

        if d == 0:
            return np.nan

        return round(n / d * 100, 2)



    test3_df = carica_ultimi_run(
        "test_3_generation_20",
        "test_3_generation_20"
    )

    if test3_df.empty:
        raise ValueError(
            "Non trovo risultati del Test 3."
        )


    print("RUN DEL TEST 3")

    show(
        test3_df[
            [
                "model",
                "dataset",
                "problem_id",
                "status",
                "elapsed_seconds"
            ]
        ]
    )


    #cerchiamo i file di revisione nelle cartelle dei risultati
    search_roots_test3 = []

    if True:

        search_roots_test3.append(
            Path(EXPERIMENTS_DIR).resolve()
        )


    #aggiungiamo le cartelle dei jsonl
    for source in test3_df["_source_jsonl"].dropna().unique():

        search_roots_test3.append(
            Path(source).resolve().parent
        )



    #eliminiamo cartelle duplicate
    search_roots_test3 = list({
        str(path): path
        for path in search_roots_test3
    }.values())


    #le revisioni del Test 3 si chiamano review_<modello>_3.jsonl
    #(es. review_gemma_3.jsonl) e stanno accanto ai risultati del modello
    review_paths_test3 = set()

    for root in search_roots_test3:

        if root.is_dir():

            review_paths_test3.update(
                root.rglob("review_*_3.jsonl")
            )


    review_paths_test3 = sorted(review_paths_test3)

    print("\nFile di revisione trovati:")

    for path in review_paths_test3:
        print(path)


    #carichiamo le annotazioni
    review_records_test3 = []

    for review_path in review_paths_test3:

        for annotation in leggi_jsonl_vlm(review_path):

            if annotation.get("test") != "test_3_generation_20":
                continue

            review_records_test3.append(annotation)


    print(
        "\nAnnotazioni Test 3 caricate:",
        len(review_records_test3)
    )



    review_lookup_test3 = {}

    for annotation in review_records_test3:

        source = path_key_test3(
            annotation.get("source_jsonl")
        )

        model = str(
            annotation.get("model", "")
        )

        task_id = str(
            annotation.get("task_id", "")
        )

        #il revisore salva il rango e, come fallback, item_key
        rank_value = annotation.get("rank")

        if rank_value is None:
            rank_value = annotation.get("item_key")

        try:
            rank = int(rank_value)

        except (TypeError, ValueError):
            continue

        key = (
            source,
            model,
            task_id,
            rank
        )

        assessment = normalizza_assessment_test3(
            annotation.get("assessment")
        )

        #se esistono più revisioni dello stesso elemento
        #manteniamo quella aggiornata più recentemente
        previous = review_lookup_test3.get(key)

        updated_at = str(
            annotation.get("updated_at", "")
        )

        if (
            previous is None
            or updated_at >= previous["updated_at"]
        ):

            review_lookup_test3[key] = {

                "assessment": assessment,
                "updated_at": updated_at
            }


    #indice degli output non interpretabili
    unparsed_lookup_test3 = {}

    for annotation in review_records_test3:

        if annotation.get("item_type") != "generation_output":
            continue

        key = (
            path_key_test3(annotation.get("source_jsonl")),
            str(annotation.get("model", "")),
            str(annotation.get("task_id", ""))
        )

        unparsed_lookup_test3[key] = normalizza_assessment_test3(
            annotation.get("assessment")
        )


    print(
        "Ipotesi con annotazione:",
        len(review_lookup_test3)
    )

    hypothesis_rows = []
    problem_rows = []

    for record in test3_df.to_dict("records"):

        hypotheses = estrai_hypotheses_test3(record)

        source_key = path_key_test3(
            record.get("_source_jsonl")
        )

        task_id = str(
            record.get("task_id", "")
        )

        model = str(
            record.get("model", "")
        )

        model_label = record.get("model_label", model)
        dataset = record.get("dataset")
        problem_id = record.get("problem_id")

        assessments = []


        #recuperiamo il giudizio di ogni ipotesi
        for rank, hypothesis in enumerate(
            hypotheses,
            start=1
        ):

            review_key = (
                source_key,
                model,
                task_id,
                rank
            )

            annotation = review_lookup_test3.get(review_key)

            assessment = (
                annotation["assessment"]
                if annotation is not None
                else "not_reviewed"
            )

            assessments.append(assessment)

            hypothesis_rows.append({

                "model": model,
                "model_label": model_label,
                "dataset": dataset,
                "problem_id": problem_id,
                "task_id": task_id,

                "rank": rank,

                "left_rule": hypothesis.get("left_rule", ""),
                "right_rule": hypothesis.get("right_rule", ""),

                "assessment": assessment,

                "source_jsonl": record.get("_source_jsonl")
            })


        #conteggi delle revisioni
        n_hypotheses = len(hypotheses)

        n_correct = assessments.count("correct")
        n_partial = assessments.count("partial")
        n_incorrect = assessments.count("incorrect")
        n_uncertain = assessments.count("uncertain")
        n_not_reviewed = assessments.count("not_reviewed")

        n_reviewed = (
            n_correct
            + n_partial
            + n_incorrect
            + n_uncertain
        )

        n_assessable = (
            n_correct
            + n_partial
            + n_incorrect
        )


        #completezza della revisione
        review_complete = (
            n_hypotheses > 0
            and n_not_reviewed == 0
        )

        semantic_review_complete = (
            n_hypotheses > 0
            and n_assessable == n_hypotheses
        )


        #Hit@K
        hit_at_1 = calcola_hit_test3(
            assessments, 1
        )

        hit_at_5 = calcola_hit_test3(
            assessments, 5
        )

        hit_at_10 = calcola_hit_test3(
            assessments, 10
        )

        hit_at_20 = calcola_hit_test3(
            assessments, 20
        )


        #Hit@20 meno rigoroso: corretto o parziale
        partial_hit_at_20 = calcola_hit_test3(
            assessments,
            20,
            partial_allowed=True
        )


        #MRR: reciprocal rank della prima coppia interamente corretta
        mrr = calcola_mrr_test3(
            assessments
        )


        #primo rango sicuramente positivo, se presente
        correct_ranks = [
            rank
            for rank, assessment in enumerate(
                assessments,
                start=1
            )
            if assessment == "correct"
        ]

        first_correct_rank = (
            min(correct_ranks)
            if correct_ranks else np.nan
        )


        #controlliamo eventuali output non interpretabili
        unparsed_key = (
            source_key,
            model,
            task_id
        )

        unparsed_assessment = unparsed_lookup_test3.get(
            unparsed_key,
            "not_reviewed"
        )


        problem_rows.append({

            "model": model,
            "model_label": model_label,
            "dataset": dataset,
            "problem_id": problem_id,
            "task_id": task_id,

            "num_hypotheses": n_hypotheses,
            "output_20": n_hypotheses == 20,

            "status": record.get("status"),
            "finish_reason": record.get("finish_reason"),

            "ipotesi_corrette": n_correct,
            "ipotesi_parziali": n_partial,
            "ipotesi_sbagliate": n_incorrect,
            "ipotesi_non_valutabili": n_uncertain,
            "ipotesi_non_revisionate": n_not_reviewed,

            "ipotesi_revisionate": n_reviewed,
            "ipotesi_valutabili": n_assessable,

            "review_complete": review_complete,
            "semantic_review_complete": semantic_review_complete,

            "hit_at_1": hit_at_1,
            "hit_at_5": hit_at_5,
            "hit_at_10": hit_at_10,
            "hit_at_20": hit_at_20,

            "partial_hit_at_20": partial_hit_at_20,

            "first_correct_rank": first_correct_rank,
            "mrr": mrr,

            "unparsed_output_assessment": unparsed_assessment,

            "elapsed_seconds": record.get("elapsed_seconds"),
            "source_jsonl": record.get("_source_jsonl")
        })


    ipotesi_test3 = pd.DataFrame(hypothesis_rows)
    problemi_test3 = pd.DataFrame(problem_rows)


    metriche_test3 = []

    for (model, dataset), frame in problemi_test3.groupby(
        ["model_label", "dataset"],
        dropna=False
    ):

        n_problems = len(frame)

        row = {

            "model": model,
            "dataset": dataset,

            "problemi": n_problems,

            "output_con_20_ipotesi": int(
                frame["output_20"].sum()
            ),

            "output_con_20_ipotesi_%": percentuale_test3(
                int(frame["output_20"].sum()),
                n_problems
            ),

            "ipotesi_medie_generate": round(
                frame["num_hypotheses"].mean(), 2
            ) if n_problems else np.nan,

            "problemi_con_revisione_completa": int(
                frame["review_complete"].sum()
            ),

            "revisione_completa_%": percentuale_test3(
                int(frame["review_complete"].sum()),
                n_problems
            ),

            "problemi_con_revisione_semantica_completa": int(
                frame["semantic_review_complete"].sum()
            ),

            "revisione_semantica_completa_%": percentuale_test3(
                int(frame["semantic_review_complete"].sum()),
                n_problems
            )
        }


        #metriche Hit@K e copertura
        for k in [1, 5, 10, 20]:

            column = f"hit_at_{k}"

            valid = frame[column].dropna()

            row[f"problemi_hit{k}_valutabili"] = len(valid)

            row[f"copertura_hit{k}_%"] = percentuale_test3(
                len(valid),
                n_problems
            )

            row[f"hit_at_{k}_%"] = round(
                valid.mean() * 100, 2
            ) if not valid.empty else np.nan


        #misura meno rigorosa: corretta o parziale
        partial_valid = frame["partial_hit_at_20"].dropna()

        row["partial_hit_at_20_%"] = round(
            partial_valid.mean() * 100, 2
        ) if not partial_valid.empty else np.nan


        #MRR
        valid_mrr = frame["mrr"].dropna()

        row["problemi_mrr_valutabili"] = len(valid_mrr)

        row["mrr"] = round(
            valid_mrr.mean(), 4
        ) if not valid_mrr.empty else np.nan


        #rango medio della prima ipotesi corretta
        valid_ranks = frame["first_correct_rank"].dropna()

        row["primo_rango_corretto_medio"] = round(
            valid_ranks.mean(), 2
        ) if not valid_ranks.empty else np.nan


        #media delle ipotesi corrette per problema
        row["ipotesi_corrette_medie"] = round(
            frame["ipotesi_corrette"].mean(), 2
        )


        metriche_test3.append(row)


    metriche_test3 = pd.DataFrame(metriche_test3)

    CATEGORIE_TEST3 = [
        "correct",
        "partial",
        "incorrect",
        "uncertain",
        "not_reviewed"
    ]


    if not ipotesi_test3.empty:

        semantica_test3 = (
            ipotesi_test3
            .groupby(
                ["model_label", "dataset", "assessment"],
                dropna=False
            )
            .size()
            .unstack(fill_value=0)
            .reindex(
                columns=CATEGORIE_TEST3,
                fill_value=0
            )
        )

        #percentuali sul totale delle ipotesi generate
        semantica_test3_pct = semantica_test3.div(
            semantica_test3.sum(axis=1).replace(0, np.nan),
            axis=0
        ) * 100

    else:

        semantica_test3 = pd.DataFrame()
        semantica_test3_pct = pd.DataFrame()


    #metriche semantiche aggregate
    metriche_semantiche_test3 = []

    for (model, dataset), frame in ipotesi_test3.groupby(
        ["model_label", "dataset"],
        dropna=False
    ):

        counts = frame["assessment"].value_counts()

        n_total = len(frame)

        n_correct = int(counts.get("correct", 0))
        n_partial = int(counts.get("partial", 0))
        n_incorrect = int(counts.get("incorrect", 0))
        n_uncertain = int(counts.get("uncertain", 0))
        n_not_reviewed = int(counts.get("not_reviewed", 0))

        n_assessable = (
            n_correct + n_partial + n_incorrect
        )

        n_reviewed = (
            n_assessable + n_uncertain
        )

        metriche_semantiche_test3.append({

            "model": model,
            "dataset": dataset,

            "ipotesi_generate": n_total,

            "corrette": n_correct,
            "parziali": n_partial,
            "sbagliate": n_incorrect,

            "non_valutabili": n_uncertain,
            "non_revisionate": n_not_reviewed,

            "review_coverage_%": percentuale_test3(
                n_reviewed,
                n_total
            ),

            "semantic_coverage_%": percentuale_test3(
                n_assessable,
                n_total
            ),

            "corrette_%": percentuale_test3(
                n_correct,
                n_assessable
            ),

            "parziali_%": percentuale_test3(
                n_partial,
                n_assessable
            ),

            "sbagliate_%": percentuale_test3(
                n_incorrect,
                n_assessable
            )
        })


    metriche_semantiche_test3 = pd.DataFrame(
        metriche_semantiche_test3
    )


    metriche_rango_test3 = []

    if not ipotesi_test3.empty:

        for (model, dataset, rank), frame in ipotesi_test3.groupby(
            ["model_label", "dataset", "rank"],
            dropna=False
        ):

            counts = frame["assessment"].value_counts()

            n = len(frame)

            n_correct = int(counts.get("correct", 0))
            n_partial = int(counts.get("partial", 0))
            n_incorrect = int(counts.get("incorrect", 0))

            n_assessable = (
                n_correct + n_partial + n_incorrect
            )

            metriche_rango_test3.append({

                "model": model,
                "dataset": dataset,
                "rank": rank,

                "ipotesi_generate": n,

                "corrette": n_correct,
                "parziali": n_partial,
                "sbagliate": n_incorrect,

                "valutate": n_assessable,

                "corrette_%": percentuale_test3(
                    n_correct,
                    n_assessable
                )
            })


    metriche_rango_test3 = pd.DataFrame(
        metriche_rango_test3
    )


    metriche_tecniche_test3 = (
        test3_df
        .groupby(
            ["model_label", "dataset"],
            dropna=False
        )
        .agg(

            problemi=("task_id", "count"),

            tempo_medio_s=("elapsed_seconds", "mean"),

            tempo_mediano_s=("elapsed_seconds", "median"),

            tempo_totale_s=("elapsed_seconds", "sum")
        )
        .reset_index()
    )


    #aggiungiamo gli stati delle risposte
    status_counts_test3 = (
        test3_df
        .groupby(
            ["model_label", "dataset", "status"],
            dropna=False
        )
        .size()
        .unstack(fill_value=0)
    )

    metriche_tecniche_test3 = metriche_tecniche_test3.merge(
        status_counts_test3,
        on=["model_label", "dataset"],
        how="left"
    )


    metriche_tecniche_test3["tempo_medio_s"] = (
        metriche_tecniche_test3["tempo_medio_s"].round(2)
    )

    metriche_tecniche_test3["tempo_mediano_s"] = (
        metriche_tecniche_test3["tempo_mediano_s"].round(2)
    )

    metriche_tecniche_test3["tempo_totale_min"] = (
        metriche_tecniche_test3["tempo_totale_s"] / 60
    ).round(2)


    paired_test3 = problemi_test3.pivot_table(

        index=["dataset", "problem_id"],

        columns="model",

        values=[
            "hit_at_20",
            "mrr"
        ],

        aggfunc="first"
    )


    if not paired_test3.empty:

        paired_test3.columns = [
            f"{metric}_{model}"
            for metric, model in paired_test3.columns
        ]

        paired_test3 = paired_test3.reset_index()


        if {
            f"hit_at_20_{PAIR[0]}",
            f"hit_at_20_{PAIR[1]}"
        }.issubset(paired_test3.columns):

            valid_pairs = paired_test3.dropna(
                subset=[
                    f"hit_at_20_{PAIR[0]}",
                    f"hit_at_20_{PAIR[1]}"
                ]
            ).copy()

            valid_pairs["confronto_hit20"] = np.select(
                [

                    valid_pairs[f"hit_at_20_{PAIR[0]}"]
                    > valid_pairs[f"hit_at_20_{PAIR[1]}"],

                    valid_pairs[f"hit_at_20_{PAIR[0]}"]
                    < valid_pairs[f"hit_at_20_{PAIR[1]}"]
                ],

                [
                    f"{NAME_A} migliore",
                    f"{NAME_B} migliore"
                ],

                default="Parità"
            )

            paired_test3 = valid_pairs

        else:

            paired_test3 = pd.DataFrame()

    else:

        paired_test3 = pd.DataFrame()


    TEST3_METRICS_DIR = (
        Path(EXPERIMENTS_DIR) / "test3_comparison"
    )

    TEST3_METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    print("\n1. HIT@K E RANKING")

    show(metriche_test3)


    print("\n2. METRICHE SEMANTICHE")

    show(metriche_semantiche_test3)


    print("\n3. DETTAGLIO DELLA REVISIONE")

    show(semantica_test3)


    print("\n4. ANALISI PER POSIZIONE DELL'IPOTESI")

    show(metriche_rango_test3)


    print("\n5. METRICHE TECNICHE")

    show(metriche_tecniche_test3)


    print("\n6. DETTAGLIO PER PROBLEMA")

    show(
        problemi_test3[
            [
                "model_label",
                "dataset",
                "problem_id",
                "num_hypotheses",
                "ipotesi_corrette",
                "ipotesi_parziali",
                "ipotesi_sbagliate",
                "ipotesi_revisionate",
                "hit_at_1",
                "hit_at_5",
                "hit_at_10",
                "hit_at_20",
                "mrr"
            ]
        ]
    )


    if not paired_test3.empty:

        print("\n7. CONFRONTO DIRETTO TRA I DUE MODELLI")

        show(paired_test3["confronto_hit20"].value_counts())


    ipotesi_test3.to_csv(
        TEST3_METRICS_DIR / "test3_dettaglio_ipotesi.csv",
        index=False
    )

    problemi_test3.to_csv(
        TEST3_METRICS_DIR / "test3_dettaglio_problemi.csv",
        index=False
    )

    metriche_test3.to_csv(
        TEST3_METRICS_DIR / "test3_hit_at_k_mrr.csv",
        index=False
    )

    metriche_semantiche_test3.to_csv(
        TEST3_METRICS_DIR / "test3_metriche_semantiche.csv",
        index=False
    )

    semantica_test3.to_csv(
        TEST3_METRICS_DIR / "test3_semantica_conteggi.csv"
    )

    metriche_rango_test3.to_csv(
        TEST3_METRICS_DIR / "test3_metriche_per_rango.csv",
        index=False
    )

    metriche_tecniche_test3.to_csv(
        TEST3_METRICS_DIR / "test3_metriche_tecniche.csv",
        index=False
    )

    paired_test3.to_csv(
        TEST3_METRICS_DIR / "test3_confronto_modelli.csv",
        index=False
    )


    if not metriche_test3.empty:

        plot_hit = metriche_test3.copy()

        plot_hit["gruppo"] = (
            plot_hit["model"]
            + "\n"
            + plot_hit["dataset"]
        )

        plot_hit = plot_hit.set_index("gruppo")[
            [
                "hit_at_1_%",
                "hit_at_5_%",
                "hit_at_10_%",
                "hit_at_20_%"
            ]
        ]

        fig, ax = plt.subplots(figsize=(11, 6))

        plot_hit.plot(
            kind="bar",
            ax=ax,
            width=0.75
        )

        ax.set_title("Test 3 — Hit@K")
        ax.set_ylabel("Problemi con almeno una coppia corretta (%)")
        ax.set_xlabel("")
        ax.set_ylim(0, 100)

        ax.legend(
            title="Metrica"
        )

        ax.tick_params(
            axis="x",
            rotation=0
        )

        fig.tight_layout()

        fig.savefig(
            TEST3_METRICS_DIR / "01_hit_at_k.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close("all")
        plt.close(fig)


    if not metriche_semantiche_test3.empty:

        plot_semantic = metriche_semantiche_test3.copy()

        plot_semantic["gruppo"] = (
            plot_semantic["model"]
            + "\n"
            + plot_semantic["dataset"]
        )

        plot_semantic = plot_semantic.set_index(
            "gruppo"
        )[
            [
                "corrette_%",
                "parziali_%",
                "sbagliate_%"
            ]
        ]

        fig, ax = plt.subplots(figsize=(10, 6))

        plot_semantic.plot(
            kind="bar",
            stacked=True,
            ax=ax,
            width=0.7
        )

        ax.set_title(
            "Test 3 — Distribuzione della valutazione semantica"
        )

        ax.set_ylabel(
            "Percentuale delle ipotesi valutabili"
        )

        ax.set_xlabel("")
        ax.set_ylim(0, 100)

        ax.legend(
            title="Giudizio",
            bbox_to_anchor=(1.02, 1),
            loc="upper left"
        )

        ax.tick_params(
            axis="x",
            rotation=0
        )

        fig.tight_layout()

        fig.savefig(
            TEST3_METRICS_DIR / "02_semantica_ipotesi.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close("all")
        plt.close(fig)


    if not metriche_semantiche_test3.empty:

        plot_coverage = metriche_semantiche_test3.copy()

        plot_coverage["gruppo"] = (
            plot_coverage["model"]
            + "\n"
            + plot_coverage["dataset"]
        )

        plot_coverage = plot_coverage.set_index(
            "gruppo"
        )[
            [
                "review_coverage_%",
                "semantic_coverage_%"
            ]
        ]

        fig, ax = plt.subplots(figsize=(10, 5))

        plot_coverage.plot(
            kind="bar",
            ax=ax,
            width=0.7
        )

        ax.set_title(
            "Test 3 — Copertura delle revisioni"
        )

        ax.set_ylabel("Percentuale delle ipotesi")
        ax.set_xlabel("")
        ax.set_ylim(0, 100)

        ax.legend(
            title="Copertura"
        )

        ax.tick_params(
            axis="x",
            rotation=0
        )

        fig.tight_layout()

        fig.savefig(
            TEST3_METRICS_DIR / "03_copertura_revisioni.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close("all")
        plt.close(fig)


    if not metriche_rango_test3.empty:

        fig, ax = plt.subplots(figsize=(12, 6))

        for (model, dataset), frame in metriche_rango_test3.groupby(
            ["model", "dataset"]
        ):

            frame = frame.sort_values("rank")

            ax.plot(
                frame["rank"],
                frame["corrette_%"],
                marker="o",
                label=f"{model} — {dataset}"
            )

        ax.set_title(
            "Test 3 — Correttezza semantica in funzione del rango"
        )

        ax.set_xlabel("Posizione dell'ipotesi")
        ax.set_ylabel("Ipotesi corrette (%)")
        ax.set_xticks(range(1, 21))
        ax.set_ylim(0, 100)

        ax.legend(
            title="Modello / dataset"
        )

        fig.tight_layout()

        fig.savefig(
            TEST3_METRICS_DIR / "04_correttezza_per_rango.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close("all")
        plt.close(fig)


    if not metriche_test3.empty:

        plot_mrr = metriche_test3.copy()

        plot_mrr["gruppo"] = (
            plot_mrr["model"]
            + "\n"
            + plot_mrr["dataset"]
        )

        plot_mrr = plot_mrr.set_index("gruppo")[
            ["mrr"]
        ]

        fig, ax = plt.subplots(figsize=(9, 5))

        plot_mrr.plot(
            kind="bar",
            ax=ax,
            legend=False,
            width=0.7
        )

        ax.set_title("Test 3 — Mean Reciprocal Rank")
        ax.set_ylabel("MRR")
        ax.set_xlabel("")
        ax.set_ylim(0, 1)

        ax.tick_params(
            axis="x",
            rotation=0
        )

        fig.tight_layout()

        fig.savefig(
            TEST3_METRICS_DIR / "05_mrr.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close("all")
        plt.close(fig)


    print("\nRIEPILOGO TEST 3")

    print(
        "Problemi caricati:",
        len(problemi_test3)
    )

    print(
        "Ipotesi estratte:",
        len(ipotesi_test3)
    )

    print(
        "Annotazioni semantiche trovate:",
        sum(
            ipotesi_test3["assessment"].isin(
                ["correct", "partial", "incorrect"]
            )
        ) if not ipotesi_test3.empty else 0
    )

    print(
        "File di revisione trovati:",
        len(review_paths_test3)
    )

    if not review_paths_test3:

        print(
            "\nATTENZIONE: non trovo i file review_<modello>_3.jsonl. "
            "Le ipotesi risultano ancora non revisionate."
        )

    print(
        "\nMetriche salvate in:",
        TEST3_METRICS_DIR
    )
