#scarica i file gguf del modello attivo (o di quello indicato) nella cache hugging face
#python -m sketchbook download-models [--model qwen38_27b] [--list] [--force]
import fnmatch
import re
import shutil

from .common import Context, setup_logging
from .server import as_list, resolve_model_files


def human(size):

    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024


#restituisce i file del repository con le dimensioni
def list_repo(repo_id):

    from huggingface_hub import HfApi

    info = HfApi().model_info(repo_id, files_metadata=True)

    return {sibling.rfilename: (sibling.size or 0) for sibling in info.siblings}


#il primo pattern che trova un file vince
def resolve_pattern(files, patterns, what):

    for pattern in patterns:

        matches = sorted(fnmatch.filter(files, pattern))

        if matches:
            return matches[0]

    raise FileNotFoundError(
        f"Nessun file del repository corrisponde a {what}: {patterns}. "
        "Usa --list per vedere i file disponibili."
    )


#se il file è il primo pezzo di un modello diviso, scarichiamo anche gli altri
def download_pattern(filename):

    return re.sub(r"-\d{5}-of-(\d{5})\.gguf$", r"-*-of-\1.gguf", filename)


def run(model=None, list_only=False, force=False, skip_disk_check=False):

    from huggingface_hub import snapshot_download

    ctx = Context(model=model)
    ctx.make_dirs()
    logger = setup_logging("download_models", ctx.logs_dir)

    info = ctx.model_info
    repo_id = info.get("hf_repo")

    if not repo_id:
        raise SystemExit(
            f"Il modello {ctx.active_model} non ha hf_repo nel config: "
            "va copiato a mano oppure indicato con model_path e mmproj_path."
        )

    logger.info(f"Modello: {ctx.model_label} ({repo_id})")

    files = list_repo(repo_id)

    if list_only:

        for name, size in sorted(files.items()):
            print(f"{human(size):>10}  {name}")

        return

    #scegliamo i file da scaricare
    model_file = resolve_pattern(files, as_list(info["model_file"]), "model_file")
    mmproj_file = resolve_pattern(files, as_list(info["mmproj_file"]), "mmproj_file")

    patterns = [download_pattern(model_file), mmproj_file]
    to_download = {
        name: size for name, size in files.items()
        if any(fnmatch.fnmatch(name, pattern) for pattern in patterns)
    }
    total = sum(to_download.values())

    logger.info("File da scaricare:")

    for name, size in sorted(to_download.items()):
        logger.info(f"  {human(size):>10}  {name}")

    logger.info(f"Totale: {human(total)}")

    #controlliamo lo spazio disponibile prima di cominciare
    ctx.hf_hub_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(ctx.hf_hub_dir).free

    logger.info(f"Cache: {ctx.hf_hub_dir} (liberi: {human(free)})")

    if not skip_disk_check and free < total * 1.05:
        raise SystemExit(
            f"Spazio insufficiente: servono {human(total)} e ce ne sono {human(free)}. "
            "Sposta la cache su un disco più grande con: export HF_HOME=/percorso/grande/hf"
        )

    #scarichiamo (i download interrotti riprendono da dove si erano fermati)
    snapshot_download(
        repo_id=repo_id,
        allow_patterns=patterns,
        cache_dir=str(ctx.hf_hub_dir),
        force_download=force
    )

    #verifichiamo che il server riesca a trovare i file
    model_path, mmproj_path = resolve_model_files(ctx)

    logger.info("Download completato e verificato.")
    logger.info(f"File GGUF: {model_path}")
    logger.info(f"File mmproj: {mmproj_path}")
