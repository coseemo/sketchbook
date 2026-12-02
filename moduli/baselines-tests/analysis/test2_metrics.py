#metriche del Test 2 (applicazione della regola): tabelle e grafici salvati in <experiments_dir>/test2_comparison
#non richiede revisioni manuali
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

    #SECONDO TEST - RISULTATI


    #etichette dei modelli
    MODEL_LABELS_VLM = dict(labels)


    #lettura dei jsonl
    def leggi_jsonl_vlm(path):

        records = []

        with Path(path).open("r", encoding="utf-8") as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                try:
                    records.append(json.loads(line))

                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"JSON non valido in {path}, riga {line_number}: {error}"
                    )

        return records


    #carichiamo l'ultimo run disponibile per ogni modello
    def carica_ultimi_run(test_prefix, test_name):

        rows = []

        for model_key, model_label in MODEL_LABELS_VLM.items():

            model_dir = Path(EXPERIMENTS_DIR) / model_key

            if not model_dir.is_dir():
                continue

            candidates = sorted(
                model_dir.glob(f"{test_prefix}_*.jsonl"),
                key=lambda path: path.stat().st_mtime,
                reverse=True
            )

            for path in candidates:

                records = leggi_jsonl_vlm(path)

                selected = [
                    record for record in records
                    if record.get("model") == model_key
                    and record.get("test") == test_name
                ]

                if not selected:
                    continue

                for record in selected:

                    record["_source_jsonl"] = str(path.resolve())

                    record["model_label"] = record.get(
                        "model_label",
                        model_label
                    )

                    rows.append(record)

                #manteniamo soltanto il run più recente
                break

        return pd.DataFrame(rows)


    #normalizziamo le risposte
    def normalizza_yes_no(value):

        if value is None:
            return None

        value = str(value).strip().upper()

        if value in ["YES", "NO"]:
            return value

        return None


    #calcoliamo una percentuale senza divisioni per zero
    def percentuale_test2(numeratore, denominatore):

        if denominatore == 0:
            return np.nan

        return round(numeratore / denominatore * 100, 2)


    #carichiamo i risultati
    test2_df = carica_ultimi_run(
        "test_2_rule_application",
        "test_2_rule_application"
    )

    if test2_df.empty:
        raise ValueError(
            "Non trovo risultati del Test 2. "
            "Esegui prima l'inferenza per almeno un modello."
        )


    #costruiamo il dettaglio delle classificazioni
    test2_rows = []

    for record in test2_df.to_dict("records"):

        gold = normalizza_yes_no(
            record.get("correct_answer")
        )

        prediction = normalizza_yes_no(
            record.get("predicted_answer")
        )

        if prediction is None:

            parsed = record.get("parsed_response")

            if isinstance(parsed, dict):

                prediction = normalizza_yes_no(
                    parsed.get("membership")
                    or parsed.get("answer")
                )


        if gold is None:
            continue


        image_side = str(
            record.get("image_side", "")
        ).strip().lower()

        rule_side = str(
            record.get("rule_side", "")
        ).strip().lower()

        test2_rows.append({

            "model": record.get("model"),
            "model_label": record.get("model_label"),
            "dataset": record.get("dataset"),

            "problem_id": record.get("problem_id"),
            "task_id": record.get("task_id"),

            "image_path": record.get("image_path"),
            "image_side": image_side,
            "image_index": record.get("image_index"),
            "rule_side": rule_side,

            "correct_answer": gold,

            "prediction": prediction,
            "prediction_label": prediction or "NON PARSABILE",

            #un output non interpretabile conta come errore
            "is_correct": prediction == gold,

            "response_valid": prediction in ["YES", "NO"],

            "status": record.get("status"),
            "elapsed_seconds": record.get("elapsed_seconds")
        })


    dettaglio_test2 = pd.DataFrame(test2_rows)

    if dettaglio_test2.empty:
        raise ValueError("Nessun risultato del Test 2 valutabile.")


    print("Richieste caricate:", len(dettaglio_test2))
    print(
        "Modelli:",
        dettaglio_test2["model_label"].unique().tolist()
    )


    metriche_test2 = []

    for (model, dataset), frame in dettaglio_test2.groupby(
        ["model_label", "dataset"],
        dropna=False
    ):

        y_true = frame["correct_answer"]
        y_pred = frame["prediction"]

        n = len(frame)

        #conteggi della matrice binaria
        tp = int(
            ((y_true == "YES") & (y_pred == "YES")).sum()
        )

        tn = int(
            ((y_true == "NO") & (y_pred == "NO")).sum()
        )

        fp_yes = int(
            ((y_true == "NO") & (y_pred == "YES")).sum()
        )

        fp_no = int(
            ((y_true == "YES") & (y_pred == "NO")).sum()
        )

        #precision e recall per YES
        precision_yes = (
            tp / (tp + fp_yes)
            if (tp + fp_yes) else np.nan
        )

        recall_yes = (
            tp / (y_true == "YES").sum()
            if (y_true == "YES").sum() else np.nan
        )

        #precision e recall per NO
        precision_no = (
            tn / (tn + fp_no)
            if (tn + fp_no) else np.nan
        )

        recall_no = (
            tn / (y_true == "NO").sum()
            if (y_true == "NO").sum() else np.nan
        )

        #f1 per classe
        f1_yes = (
            2 * precision_yes * recall_yes /
            (precision_yes + recall_yes)
            if (
                not pd.isna(precision_yes)
                and not pd.isna(recall_yes)
                and precision_yes + recall_yes > 0
            )
            else 0.0
        )

        f1_no = (
            2 * precision_no * recall_no /
            (precision_no + recall_no)
            if (
                not pd.isna(precision_no)
                and not pd.isna(recall_no)
                and precision_no + recall_no > 0
            )
            else 0.0
        )

        macro_f1 = np.mean([f1_yes, f1_no])

        valid_frame = frame[
            frame["response_valid"]
        ]

        if (
            len(valid_frame) > 0
            and valid_frame["correct_answer"].nunique() == 2
            and valid_frame["prediction"].nunique() == 2
        ):

            valid_tp = (
                (valid_frame["correct_answer"] == "YES")
                & (valid_frame["prediction"] == "YES")
            ).sum()

            valid_tn = (
                (valid_frame["correct_answer"] == "NO")
                & (valid_frame["prediction"] == "NO")
            ).sum()

            valid_fp = (
                (valid_frame["correct_answer"] == "NO")
                & (valid_frame["prediction"] == "YES")
            ).sum()

            valid_fn = (
                (valid_frame["correct_answer"] == "YES")
                & (valid_frame["prediction"] == "NO")
            ).sum()

            denominator_mcc = np.sqrt(
                (valid_tp + valid_fp)
                * (valid_tp + valid_fn)
                * (valid_tn + valid_fp)
                * (valid_tn + valid_fn)
            )

            mcc = (
                (valid_tp * valid_tn - valid_fp * valid_fn)
                / denominator_mcc
                if denominator_mcc > 0
                else np.nan
            )

            observed_agreement = (
                valid_frame["correct_answer"]
                == valid_frame["prediction"]
            ).mean()

            actual_yes_rate = (
                valid_frame["correct_answer"] == "YES"
            ).mean()

            predicted_yes_rate = (
                valid_frame["prediction"] == "YES"
            ).mean()

            expected_agreement = (
                actual_yes_rate * predicted_yes_rate
                + (1 - actual_yes_rate) * (1 - predicted_yes_rate)
            )

            kappa = (
                (observed_agreement - expected_agreement)
                / (1 - expected_agreement)
                if expected_agreement < 1
                else np.nan
            )

        else:

            mcc = np.nan
            kappa = np.nan


        metriche_test2.append({

            "model": model,
            "dataset": dataset,

            "richieste": n,

            "YES_attesi": int((y_true == "YES").sum()),
            "NO_attesi": int((y_true == "NO").sum()),

            "accuracy_%": percentuale_test2(
                int(frame["is_correct"].sum()), n
            ),

            "balanced_accuracy_%": percentuale_test2(
                np.mean([recall_yes, recall_no]) * 100,
                100
            ) if not pd.isna(recall_yes) and not pd.isna(recall_no)
            else np.nan,

            "precision_yes_%": round(precision_yes * 100, 2)
            if not pd.isna(precision_yes) else np.nan,

            "recall_yes_%": round(recall_yes * 100, 2)
            if not pd.isna(recall_yes) else np.nan,

            "f1_yes_%": round(f1_yes * 100, 2),

            "precision_no_%": round(precision_no * 100, 2)
            if not pd.isna(precision_no) else np.nan,

            "recall_no_%": round(recall_no * 100, 2)
            if not pd.isna(recall_no) else np.nan,

            "f1_no_%": round(f1_no * 100, 2),

            "macro_f1_%": round(macro_f1 * 100, 2),

            "mcc": round(mcc, 3)
            if not pd.isna(mcc) else np.nan,

            "cohen_kappa": round(kappa, 3)
            if not pd.isna(kappa) else np.nan,

            "output_validi_%": percentuale_test2(
                int(frame["response_valid"].sum()), n
            ),

            "accuracy_su_validi_%": percentuale_test2(
                int(valid_frame["is_correct"].sum()),
                len(valid_frame)
            )
        })


    metriche_test2 = pd.DataFrame(metriche_test2)


    confusione_test2 = pd.crosstab(
        [
            dettaglio_test2["model_label"],
            dettaglio_test2["dataset"],
            dettaglio_test2["correct_answer"]
        ],
        dettaglio_test2["prediction_label"]
    ).reindex(
        columns=["YES", "NO", "NON PARSABILE"],
        fill_value=0
    )


    #versione normalizzata per riga
    confusione_test2_pct = confusione_test2.div(
        confusione_test2.sum(axis=1).replace(0, np.nan),
        axis=0
    ) * 100

    metriche_lato_test2 = []

    for (
        model,
        dataset,
        image_side,
        rule_side
    ), frame in dettaglio_test2.groupby(
        ["model_label", "dataset", "image_side", "rule_side"],
        dropna=False
    ):

        n = len(frame)

        #diagonale: immagine e regola dello stesso lato
        matching = image_side == rule_side

        expected = "YES" if matching else "NO"

        predicted_yes = int(
            (frame["prediction"] == "YES").sum()
        )

        predicted_no = int(
            (frame["prediction"] == "NO").sum()
        )

        metriche_lato_test2.append({

            "model": model,
            "dataset": dataset,

            "image_side": image_side,
            "rule_side": rule_side,

            "combinazione": (
                f"Immagine {image_side.upper()} / "
                f"Regola {rule_side.upper()}"
            ),

            "classe_attesa": expected,

            "richieste": n,

            "corrette": int(frame["is_correct"].sum()),

            "accuracy_%": percentuale_test2(
                int(frame["is_correct"].sum()), n
            ),

            "risposte_yes_%": percentuale_test2(
                predicted_yes, n
            ),

            "risposte_no_%": percentuale_test2(
                predicted_no, n
            ),

            "output_validi_%": percentuale_test2(
                int(frame["response_valid"].sum()), n
            )
        })


    metriche_lato_test2 = pd.DataFrame(metriche_lato_test2)

    #ogni immagine deve essere valutata con entrambe le regole
    pair_columns = [
        "model",
        "model_label",
        "dataset",
        "problem_id",
        "image_side",
        "image_index",
        "image_path"
    ]

    pair_rows = []

    for keys, frame in dettaglio_test2.groupby(
        pair_columns,
        dropna=False
    ):

        if not isinstance(keys, tuple):
            keys = (keys,)

        row_info = dict(zip(pair_columns, keys))

        #una coppia completa deve contenere entrambe le regole
        complete_pair = (
            len(frame) == 2
            and set(frame["rule_side"]) == {"left", "right"}
        )

        predictions_valid = (
            complete_pair
            and frame["response_valid"].all()
        )

        #ci aspettiamo una risposta YES e una NO
        structurally_consistent = (
            predictions_valid
            and set(frame["prediction"]) == {"YES", "NO"}
        )

        correct_rules = int(frame["is_correct"].sum())

        both_correct = (
            complete_pair
            and correct_rules == 2
        )

        if not complete_pair:

            outcome = "coppia incompleta"

        elif not predictions_valid:

            outcome = "output incompleto"

        elif correct_rules == 2:

            outcome = "entrambe corrette"

        elif correct_rules == 1:

            outcome = "una corretta"

        else:

            outcome = "nessuna corretta"


        row_info.update({

            "numero_risposte": len(frame),

            "coppia_completa": complete_pair,

            "output_validi": predictions_valid,

            "coerenza_yes_no": structurally_consistent,

            "regole_corrette": correct_rules,

            "entrambe_corrette": both_correct,

            "accuratezza_coppia_%": (
                correct_rules / 2 * 100
                if complete_pair else np.nan
            ),

            "esito_coppia": outcome
        })

        pair_rows.append(row_info)


    dettaglio_coppie_test2 = pd.DataFrame(pair_rows)


    #riepilogo delle prestazioni per immagine
    metriche_coppie_test2 = []

    for (model, dataset), frame in dettaglio_coppie_test2.groupby(
        ["model_label", "dataset"],
        dropna=False
    ):

        complete = frame[
            frame["coppia_completa"]
        ]

        valid_pairs = complete[
            complete["output_validi"]
        ]

        metriche_coppie_test2.append({

            "model": model,
            "dataset": dataset,

            "immagini": len(frame),

            "coppie_complete": len(complete),

            "coppie_con_output_validi": len(valid_pairs),

            "coerenza_yes_no_%": percentuale_test2(
                int(valid_pairs["coerenza_yes_no"].sum()),
                len(valid_pairs)
            ),

            "entrambe_regole_corrette_%": percentuale_test2(
                int(complete["entrambe_corrette"].sum()),
                len(complete)
            ),

            "almeno_una_regola_corretta_%": percentuale_test2(
                int((complete["regole_corrette"] >= 1).sum()),
                len(complete)
            ),

            "media_regole_corrette_per_immagine": round(
                complete["regole_corrette"].mean(), 2
            ) if not complete.empty else np.nan
        })


    metriche_coppie_test2 = pd.DataFrame(
        metriche_coppie_test2
    )


    #distribuzione degli esiti delle coppie
    distribuzione_coppie_test2 = (
        dettaglio_coppie_test2
        .groupby(
            ["model_label", "dataset", "esito_coppia"]
        )
        .size()
        .unstack(fill_value=0)
    )


    metriche_problema_test2 = (
        dettaglio_test2
        .groupby(
            ["model_label", "dataset", "problem_id"],
            dropna=False
        )
        .agg(
            richieste=("task_id", "count"),
            corrette=("is_correct", "sum"),
            output_validi=("response_valid", "sum"),
            tempo_medio_s=("elapsed_seconds", "mean")
        )
        .reset_index()
    )

    metriche_problema_test2["accuracy_%"] = (
        metriche_problema_test2["corrette"]
        / metriche_problema_test2["richieste"] * 100
    ).round(2)

    metriche_problema_test2["output_validi_%"] = (
        metriche_problema_test2["output_validi"]
        / metriche_problema_test2["richieste"] * 100
    ).round(2)

    metriche_problema_test2["tempo_medio_s"] = (
        metriche_problema_test2["tempo_medio_s"]
    ).round(2)

    metriche_tecniche_test2 = (
        dettaglio_test2
        .groupby(
            ["model_label", "dataset"],
            dropna=False
        )
        .agg(
            richieste=("task_id", "count"),

            tempo_medio_s=("elapsed_seconds", "mean"),

            tempo_mediano_s=("elapsed_seconds", "median"),

            tempo_totale_s=("elapsed_seconds", "sum")
        )
        .reset_index()
    )

    metriche_tecniche_test2["tempo_medio_s"] = (
        metriche_tecniche_test2["tempo_medio_s"].round(2)
    )

    metriche_tecniche_test2["tempo_mediano_s"] = (
        metriche_tecniche_test2["tempo_mediano_s"].round(2)
    )

    metriche_tecniche_test2["tempo_totale_min"] = (
        metriche_tecniche_test2["tempo_totale_s"] / 60
    ).round(2)


    paired_test2 = dettaglio_test2.pivot_table(
        index=["dataset", "task_id"],
        columns="model",
        values="is_correct",
        aggfunc="first"
    ).reset_index()

    if {PAIR[0], PAIR[1]}.issubset(
        paired_test2.columns
    ):

        paired_test2 = paired_test2.dropna(
            subset=[PAIR[0], PAIR[1]]
        )

        paired_test2["confronto"] = np.select(
            [
                paired_test2[PAIR[0]]
                & ~paired_test2[PAIR[1]],

                paired_test2[PAIR[1]]
                & ~paired_test2[PAIR[0]]
            ],
            [
                f"{NAME_A} migliore",
                f"{NAME_B} migliore"
            ],
            default="Parità"
        )

        confronto_diretto_test2 = (
            paired_test2["confronto"].value_counts()
        )

    else:

        paired_test2 = pd.DataFrame()
        confronto_diretto_test2 = pd.Series(dtype=int)


    print("\n1. METRICHE GENERALI E PER CLASSE")
    show(metriche_test2)

    print("\n2. MATRICE DI CONFUSIONE")
    show(confusione_test2)

    print("\n3. PRESTAZIONI PER LATO IMMAGINE E REGOLA")
    show(metriche_lato_test2)

    print("\n4. COERENZA DELLE DUE RISPOSTE PER IMMAGINE")
    show(metriche_coppie_test2)

    print("\nDISTRIBUZIONE DEGLI ESITI DELLE COPPIE")
    show(distribuzione_coppie_test2)

    print("\n5. PRESTAZIONI PER PROBLEMA")
    show(metriche_problema_test2)

    print("\n6. TEMPI DI INFERENZA")
    show(metriche_tecniche_test2)

    if not confronto_diretto_test2.empty:
        print("\n7. CONFRONTO DIRETTO TRA I DUE MODELLI")
        show(confronto_diretto_test2)

    TEST2_METRICS_DIR = (
        Path(EXPERIMENTS_DIR) / "test2_comparison"
    )

    TEST2_METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    dettaglio_test2.to_csv(
        TEST2_METRICS_DIR / "test2_dettaglio.csv",
        index=False
    )

    metriche_test2.to_csv(
        TEST2_METRICS_DIR / "test2_metriche_generali.csv",
        index=False
    )

    confusione_test2.to_csv(
        TEST2_METRICS_DIR / "test2_matrice_confusione.csv"
    )

    confusione_test2_pct.to_csv(
        TEST2_METRICS_DIR / "test2_matrice_confusione_percentuali.csv"
    )

    metriche_lato_test2.to_csv(
        TEST2_METRICS_DIR / "test2_metriche_lato_regola.csv",
        index=False
    )

    dettaglio_coppie_test2.to_csv(
        TEST2_METRICS_DIR / "test2_dettaglio_coppie.csv",
        index=False
    )

    metriche_coppie_test2.to_csv(
        TEST2_METRICS_DIR / "test2_metriche_coppie.csv",
        index=False
    )

    metriche_problema_test2.to_csv(
        TEST2_METRICS_DIR / "test2_metriche_problema.csv",
        index=False
    )

    metriche_tecniche_test2.to_csv(
        TEST2_METRICS_DIR / "test2_metriche_tecniche.csv",
        index=False
    )

    paired_test2.to_csv(
        TEST2_METRICS_DIR / "test2_confronto_modelli.csv",
        index=False
    )


    #accuracy, macro f1 e accuracy sugli output validi
    if not metriche_test2.empty:

        plot_performance = metriche_test2.copy()

        plot_performance["gruppo"] = (
            plot_performance["model"]
            + "\n"
            + plot_performance["dataset"]
        )

        plot_performance = plot_performance.set_index(
            "gruppo"
        )[
            [
                "accuracy_%",
                "macro_f1_%",
                "accuracy_su_validi_%"
            ]
        ]

        fig, ax = plt.subplots(figsize=(10, 5))

        plot_performance.plot(
            kind="bar",
            ax=ax,
            width=0.75
        )

        ax.set_title("Test 2 — Prestazioni di classificazione")
        ax.set_ylabel("Percentuale")
        ax.set_xlabel("")
        ax.set_ylim(0, 100)
        ax.legend(title="Metrica")
        ax.tick_params(axis="x", rotation=0)

        fig.tight_layout()

        fig.savefig(
            TEST2_METRICS_DIR / "01_prestazioni_generali.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close("all")
        plt.close(fig)


    #recall delle due classi
    if not metriche_test2.empty:

        plot_recall = metriche_test2.copy()

        plot_recall["gruppo"] = (
            plot_recall["model"]
            + "\n"
            + plot_recall["dataset"]
        )

        plot_recall = plot_recall.set_index(
            "gruppo"
        )[
            [
                "recall_yes_%",
                "recall_no_%"
            ]
        ]

        fig, ax = plt.subplots(figsize=(10, 5))

        plot_recall.plot(
            kind="bar",
            ax=ax,
            width=0.7
        )

        ax.set_title("Test 2 — Recall per classe")
        ax.set_ylabel("Recall (%)")
        ax.set_xlabel("")
        ax.set_ylim(0, 100)
        ax.legend(title="Classe")
        ax.tick_params(axis="x", rotation=0)

        fig.tight_layout()

        fig.savefig(
            TEST2_METRICS_DIR / "02_recall_per_classe.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close("all")
        plt.close(fig)


    #accuratezza sulle quattro combinazioni immagine-regola
    if not metriche_lato_test2.empty:

        plot_side = metriche_lato_test2.copy()

        plot_side["gruppo"] = (
            plot_side["model"]
            + "\n"
            + plot_side["dataset"]
        )

        plot_side["combinazione"] = (
            plot_side["image_side"].str.upper()
            + " immagine / "
            + plot_side["rule_side"].str.upper()
            + " regola"
        )

        side_pivot = plot_side.pivot_table(
            index="combinazione",
            columns="gruppo",
            values="accuracy_%",
            aggfunc="first"
        )

        fig, ax = plt.subplots(figsize=(11, 6))

        side_pivot.plot(
            kind="bar",
            ax=ax,
            width=0.75
        )

        ax.set_title("Test 2 — Accuratezza per lato immagine e lato regola")
        ax.set_ylabel("Accuracy (%)")
        ax.set_xlabel("")
        ax.set_ylim(0, 100)
        ax.legend(
            title="Modello / dataset",
            bbox_to_anchor=(1.02, 1),
            loc="upper left"
        )
        ax.tick_params(axis="x", rotation=20)

        fig.tight_layout()

        fig.savefig(
            TEST2_METRICS_DIR / "03_accuracy_lati.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close("all")
        plt.close(fig)


    #accuratezza stretta per coppia di risposte
    if not metriche_coppie_test2.empty:

        plot_pairs = metriche_coppie_test2.copy()

        plot_pairs["gruppo"] = (
            plot_pairs["model"]
            + "\n"
            + plot_pairs["dataset"]
        )

        plot_pairs = plot_pairs.set_index(
            "gruppo"
        )[
            [
                "coerenza_yes_no_%",
                "entrambe_regole_corrette_%",
                "almeno_una_regola_corretta_%"
            ]
        ]

        fig, ax = plt.subplots(figsize=(11, 5))

        plot_pairs.plot(
            kind="bar",
            ax=ax,
            width=0.75
        )

        ax.set_title("Test 2 — Coerenza e correttezza per immagine")
        ax.set_ylabel("Percentuale delle immagini")
        ax.set_xlabel("")
        ax.set_ylim(0, 100)
        ax.legend(
            title="Metrica",
            bbox_to_anchor=(1.02, 1),
            loc="upper left"
        )
        ax.tick_params(axis="x", rotation=0)

        fig.tight_layout()

        fig.savefig(
            TEST2_METRICS_DIR / "04_coerenza_per_immagine.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close("all")
        plt.close(fig)


    #matrici di confusione normalizzate

    groups = list(
        dettaglio_test2.groupby(
            ["model_label", "dataset"],
            dropna=False
        )
    )

    if groups:

        n_groups = len(groups)
        n_cols = 2
        n_rows = int(np.ceil(n_groups / n_cols))

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(13, 7.5),
            squeeze=False
        )

        prediction_labels = [
            "YES",
            "NO",
            "NON PARSABILE"
        ]

        fig.subplots_adjust(
            left=0.10,
            right=0.87,
            bottom=0.12,
            top=0.88,
            wspace=0.48,
            hspace=0.55
        )

        image = None

        for ax, ((model, dataset), frame) in zip(
            axes.flat,
            groups
        ):

            matrix = pd.crosstab(
                frame["correct_answer"],
                frame["prediction_label"],
                normalize="index"
            ).reindex(
                index=["YES", "NO"],
                columns=prediction_labels,
                fill_value=0
            ) * 100

            image = ax.imshow(
                matrix.values,
                vmin=0,
                vmax=100,
                aspect="auto"
            )

            ax.set_title(
                f"{model} — {dataset}",
                fontsize=11,
                pad=12
            )

            ax.set_xticks(range(len(prediction_labels)))
            ax.set_xticklabels(
                prediction_labels,
                rotation=15,
                ha="right"
            )

            ax.set_yticks([0, 1])
            ax.set_yticklabels([
                "YES atteso",
                "NO atteso"
            ])

            #aggiungiamo le percentuali nelle celle
            for row_index in range(matrix.shape[0]):

                for col_index in range(matrix.shape[1]):

                    value = matrix.iloc[row_index, col_index]

                    text_color = (
                        "white" if value < 25 else "black"
                    )

                    ax.text(
                        col_index,
                        row_index,
                        f"{value:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=10,
                        color=text_color
                    )

            ax.set_xlabel("Risposta del modello", labelpad=8)
            ax.set_ylabel("Risposta attesa", labelpad=8)

        for ax in axes.flat[n_groups:]:
            ax.set_visible(False)

        colorbar_ax = fig.add_axes([
            0.91,
            0.22,
            0.018,
            0.60
        ])

        fig.colorbar(
            image,
            cax=colorbar_ax,
            label="Percentuale per classe attesa"
        )

        fig.suptitle(
            "Test 2 — Matrici di confusione normalizzate",
            fontsize=14,
            y=0.96
        )

        fig.savefig(
            TEST2_METRICS_DIR / "05_matrici_confusione.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close("all")
        plt.close(fig)


    #tempi di inferenza
    if not metriche_tecniche_test2.empty:

        plot_times = metriche_tecniche_test2.copy()

        plot_times["gruppo"] = (
            plot_times["model_label"]
            + "\n"
            + plot_times["dataset"]
        )

        plot_times = plot_times.set_index(
            "gruppo"
        )[
            [
                "tempo_medio_s",
                "tempo_mediano_s"
            ]
        ]

        fig, ax = plt.subplots(figsize=(10, 5))

        plot_times.plot(
            kind="bar",
            ax=ax,
            width=0.7
        )

        ax.set_title("Test 2 — Tempi di inferenza")
        ax.set_ylabel("Secondi per richiesta")
        ax.set_xlabel("")
        ax.legend(title="Tempo")
        ax.tick_params(axis="x", rotation=0)

        fig.tight_layout()

        fig.savefig(
            TEST2_METRICS_DIR / "06_tempi_inferenza.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close("all")
        plt.close(fig)


    print("\nTutti i risultati sono stati salvati in:")
    print(TEST2_METRICS_DIR)
