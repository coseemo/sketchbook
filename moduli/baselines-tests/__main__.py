#interfaccia da riga di comando: python -m sketchbook <comando> --help
import argparse
import json
import sys


def main():

    parser = argparse.ArgumentParser(
        prog="python -m sketchbook",
        description="Esperimenti VLM su KANDY e Bongard-RWR+ eseguibili su un server remoto."
    )

    sub = parser.add_subparsers(dest="command", required=True)

    def add_model(p):
        p.add_argument("--model", help="chiave del modello in configs/config_vlm.yaml (default: models.active)")

    p = sub.add_parser("info", help="mostra le impostazioni risolte per il modello")
    add_model(p)

    p = sub.add_parser("download-data", help="scarica KANDY (github) e Bongard-RWR+ (hugging face)")
    p.add_argument("--only", nargs="+", choices=["easy", "hard", "kandy_bongard", "rwr_plus"])
    p.add_argument("--force", action="store_true", help="riscarica anche se già presenti")

    p = sub.add_parser("download-models", help="scarica i file gguf del modello")
    add_model(p)
    p.add_argument("--list", action="store_true", help="mostra i file del repository senza scaricare")
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip-disk-check", action="store_true")

    p = sub.add_parser("server", help="gestione di llama-server")
    p.add_argument("action", choices=["cmd", "run", "start", "stop", "status", "wait"],
                   help="cmd: stampa il comando | run: primo piano (tmux) | start: background | stop | status | wait")
    add_model(p)

    p = sub.add_parser("smoke", help="verifica rapida di server, testo e visione")
    add_model(p)

    sub.add_parser("check-data", help="controlla che le immagini dei manifest esistano e siano leggibili")
    sub.add_parser("build-datasets", help="prepara KANDY-Bongard, sottoinsieme RWR+ e intersezione")

    p = sub.add_parser("eda", help="analisi esplorativa dei dataset")
    p.add_argument("--only", nargs="+", choices=["easy", "hard", "kandy_bongard", "rwr_plus"])

    p = sub.add_parser("run", help="esegue i test sul server")
    add_model(p)
    p.add_argument("--tests", nargs="+", choices=["1", "2", "3", "4"], default=["1", "2", "3", "4"])
    p.add_argument("--mode", choices=["pilot", "full"], help="sovrascrive experiment.run_mode")
    p.add_argument("--resume", action="store_true", help="riprende l'ultimo run senza rifare ciò che è già valido")
    p.add_argument("--retry-invalid", action="store_true", help="con --resume rifà anche le risposte non valide")
    p.add_argument("--test2-scope", choices=["sample", "full"], help="test 2: campione da 100 richieste oppure tutte le immagini")
    p.add_argument("--workers", type=int, help="richieste in parallelo (serve server.parallel >= workers)")

    p = sub.add_parser("monitor", help="stato di server, gpu e avanzamento dei test")
    p.add_argument("--watch", type=int, metavar="SECONDI", help="aggiorna di continuo")

    p = sub.add_parser("metrics", help="metriche comparative dei test 1, 2 e 3")
    p.add_argument("--test", nargs="+", choices=["1", "2", "3", "all"], default=["all"], dest="tests")
    p.add_argument("--models", nargs="+")
    p.add_argument("--pair", nargs=2, metavar=("A", "B"), help="coppia di modelli per il confronto diretto")

    args = parser.parse_args()

    #gli import sono qui dentro così ogni comando carica solo ciò che gli serve
    if args.command == "info":
        from .common import Context
        ctx = Context(model=args.model)
        print(json.dumps({
            "modello": ctx.active_model, "etichetta": ctx.model_label,
            "server": ctx.server, "experiment": ctx.experiment,
            "cache_hf": str(ctx.hf_hub_dir), "root": str(ctx.root)
        }, indent=2, ensure_ascii=False, default=str))

    elif args.command == "download-data":
        from . import download_data
        download_data.run(only=args.only, force=args.force)

    elif args.command == "download-models":
        from . import download_models
        download_models.run(model=args.model, list_only=args.list, force=args.force,
                            skip_disk_check=args.skip_disk_check)

    elif args.command == "server":
        from . import server
        server.run(args.action, model=args.model)

    elif args.command == "smoke":
        from . import smoke
        smoke.run(model=args.model)

    elif args.command == "check-data":
        from .common import Context, setup_logging
        from .experiments.data import check_images
        ctx = Context()
        check_images(ctx, setup_logging("check_data", ctx.logs_dir))

    elif args.command == "build-datasets":
        from . import build_datasets
        build_datasets.main()

    elif args.command == "eda":
        from . import eda
        eda.run(only=args.only)

    elif args.command == "run":
        from . import runner
        runner.run(args.tests, model=args.model, mode=args.mode, resume=args.resume,
                   retry_invalid=args.retry_invalid, workers=args.workers, test2_scope=args.test2_scope)

    elif args.command == "monitor":
        from . import monitor
        monitor.run(watch=args.watch)

    elif args.command == "metrics":
        from . import metrics
        metrics.run(args.tests, models=args.models, pair=args.pair)


if __name__ == "__main__":
    sys.exit(main())
