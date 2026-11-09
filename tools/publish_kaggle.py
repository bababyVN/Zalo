"""Stage and upload the PRIVATE dataset; optionally push a Kaggle kernel.

This is a storage/deployment utility, not agent inference. It transports the
user-provided archive opaquely and never parses state.json or creates ToolEnv.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lifemate.data import find_data_root, load_items
from tools.build_kaggle import build


def kaggle(*args, capture=False):
    command = [sys.executable, str(Path(__file__).with_name("kaggle_cli.py")), *map(str, args)]
    return subprocess.run(command, check=True, text=True, encoding="utf-8",
                          capture_output=capture)


def stage(root, archive, owner, output, *, cli_args=None):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", owner):
        raise ValueError("Invalid Kaggle username")
    data_root = find_data_root(root)
    counts = {s: len(load_items(data_root, s)) for s in ("train", "public_test")}
    archive = Path(archive).resolve()
    if not archive.is_file() or archive.suffix.lower() != ".zip":
        raise ValueError("Pass the original complete competition ZIP")
    output = Path(output).resolve()
    dataset_dir = output / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    destination = dataset_dir / "lifemate-data.zip"
    if not destination.exists() or destination.stat().st_size != archive.stat().st_size:
        shutil.copyfile(archive, destination)
    slug = f"{owner}/lifemate-train-public-test"
    metadata = {"title": "LifeMate Train Public Test", "id": slug,
        "licenses": [{"name": "other"}],
        "description": "Private working copy for the registered competition team. "
                       "Original authors retain rights. Do not redistribute. "
                       f"Contains {counts['train']} train and {counts['public_test']} public input samples."}
    (dataset_dir / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    # Standalone upload path also uses the tested T4 attention/runtime recipe.
    # This clean-transcript starter does not assume an ASR dataset exists yet.
    recipe = cli_args or ["--mode", "train", "--backend", "peft", "--profile", "16gb",
        "--gpus", "2", "--grad-accum", "8", "--seq-length", "6144",
        "--max-steps", "-1", "--epochs", "1", "--time-budget-hours", "7.5",
        "--attention", "xformers"]
    kernel_dir = build(Path(__file__).resolve().parents[1], output / "kernel", recipe,
                       isolated_torch=True)
    kernel = {"id": f"{owner}/lifemate-qwen3-train-infer", "title": "Lifemate Qwen3 Train Infer",
        "code_file": "run_kaggle.py", "language": "python", "kernel_type": "script",
        "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [slug],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(kernel, indent=2), encoding="utf-8")
    return dataset_dir, kernel_dir, slug


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--output", type=Path, default=Path(".publish/kaggle"))
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--new-version", action="store_true")
    parser.add_argument("--push-kernel", action="store_true", help="Also starts a Kaggle GPU run")
    args = parser.parse_args()
    dataset, kernel, slug = stage(args.data_root, args.archive, args.owner, args.output)
    print("Staged private dataset:", dataset, flush=True)
    print("Notebook:", kernel / "lifemate_kaggle.ipynb", flush=True)
    if not args.upload:
        return
    if args.new_version:
        kaggle("datasets", "version", "-p", dataset, "-m", "Update private LifeMate data")
    else:
        # Never pass --public. Kaggle's dataset-create default is private.
        created = kaggle("datasets", "create", "-p", dataset, "-q", capture=True)
        print(created.stdout, flush=True)
        if "error" in created.stdout.lower() or "error" in created.stderr.lower():
            raise RuntimeError("Kaggle rejected dataset creation: " + created.stdout)
    print("Dataset URL:", "https://www.kaggle.com/datasets/" + slug, flush=True)
    # Bound polling by actual server state; fail visibly rather than duplicate-create.
    for attempt in range(120):
        try:
            result = kaggle("datasets", "status", slug, capture=True)
        except subprocess.CalledProcessError as exc:
            # Creation may precede read-after-write visibility by a few seconds.
            if attempt >= 5:
                raise
            time.sleep(10)
            continue
        status = result.stdout.strip()
        print(status, flush=True)
        lowered = status.lower()
        if "error" in lowered or "failed" in lowered:
            raise RuntimeError("Kaggle dataset processing failed")
        if "ready" in lowered:
            break
        time.sleep(10)
    else:
        raise TimeoutError("Dataset upload accepted but processing is still pending")
    if args.push_kernel:
        kaggle("kernels", "push", "-p", kernel)


if __name__ == "__main__":
    main()
