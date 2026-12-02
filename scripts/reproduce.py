"""Reproduce the matched ImageNet-ADM detector and external evaluations."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tarfile
from pathlib import Path

from PIL import Image
from io import BytesIO


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "external/DIRE"
REVISION = "1f89fff15f0e478307cdea9abdfe06a52fe7838a"


def bootstrap(upstream):
    if not upstream.exists():
        subprocess.run(["git", "clone", "https://github.com/ZhendongWang6/DIRE.git",
                        str(upstream)], check=True)
        subprocess.run(["git", "-C", str(upstream), "checkout", "--detach", REVISION], check=True)
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise RuntimeError(f"Expected upstream DIRE at {REVISION}, got {revision}")


def archive_at(directory, stem):
    for suffix in (".tar.gz", ".tar"):
        path = directory / (stem + suffix)
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing archive {stem}.tar[.gz] in {directory}")


def prepare(data, out, smoke):
    seen, manifest = set(), []
    sources = [(split, "imagenet", "adm", split, count, None)
               for split, count in (("train", 200), ("val", 50), ("test", 50))]
    sources += [("sdv1", "imagenet", "sdv1", "test", 50, 43),
                ("lsun_ldm", "lsun_bedroom", "ldm", "test", 50, 44)]
    for split, domain, generator, partition, count, seed in sources:
        count = min(count, 4) if smoke else count
        rng = random.Random(seed)
        for label, stem in (("0_real", "real"), ("1_fake", generator)):
            archive_path = archive_at(data / "images" / partition / domain, stem)
            directory = out / "inputs" / split / label
            directory.mkdir(parents=True, exist_ok=True)
            pool = []
            with tarfile.open(archive_path, "r|*") as archive:
                for member in archive:
                    suffix = Path(member.name).suffix.lower()
                    if not member.isfile() or suffix not in {".png", ".jpg", ".jpeg"}:
                        continue
                    blob = archive.extractfile(member).read()
                    digest = hashlib.sha256(blob).hexdigest()
                    if seed is None and digest in seen:
                        continue
                    if seed is None:
                        with Image.open(BytesIO(blob)) as image:
                            image.verify()
                        seen.add(digest)
                    pool.append((member.name, suffix, blob, digest))
                    if len(pool) == (100 if seed is not None else count):
                        break
            if len(pool) < count:
                raise RuntimeError(f"Insufficient data in {archive_path}")
            selected = rng.sample(pool, count) if seed is not None else pool
            expected = set()
            for member, suffix, blob, digest in selected:
                name = (digest if seed is None else hashlib.sha256(member.encode()).hexdigest()) + suffix
                (directory / name).write_bytes(blob)
                expected.add(name)
                manifest.append(dict(split=split, label=label, archive=archive_path.relative_to(data).as_posix(),
                                     member=member, file=f"{split}/{label}/{name}", sha256=digest))
            if expected != {p.name for p in directory.iterdir()}:
                raise RuntimeError(f"Use a fresh output directory: {directory}")
    (out / "selection.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, nargs="?")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--reconstructor", type=Path)
    parser.add_argument("--detector-init", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--bootstrap-only", action="store_true")
    parser.add_argument("--upstream-dir", type=Path, default=UPSTREAM,
                        help="reuse a checkout of the pinned upstream revision")
    a = parser.parse_args()
    upstream = a.upstream_dir.resolve()
    bootstrap(upstream)
    if a.bootstrap_only:
        return
    if any(value is None for value in (a.config, a.data_root, a.reconstructor, a.detector_init, a.output)):
        parser.error("config, data root, reconstructor, detector initialization and output are required")
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    out = a.output.resolve()
    init, reconstructor = a.detector_init.resolve(), a.reconstructor.resolve()
    if not init.is_file() or not reconstructor.is_file():
        parser.error("both checkpoints must exist")
    prepare(a.data_root.resolve(), out, a.smoke)
    env = os.environ.copy()
    roots = [str(upstream), str(upstream / "guided-diffusion")]
    env["PYTHONPATH"] = os.pathsep.join(roots + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))

    def run(script, *args):
        subprocess.run([sys.executable, "-u", str(ROOT / "src" / script), *map(str, args)],
                       env=env, check=True)

    inv, rec = cfg["inversion_steps"], cfg["reconstruction_steps"]
    residuals = {}
    for split in ("train", "val", "test", "sdv1", "lsun_ldm"):
        folder = out / "residuals" / split
        run("run_allocation.py", "--images", out / "inputs" / split, "--checkpoint", reconstructor,
            "--output", folder, "--mode", "aligned", "--configs", f"{inv}:{rec}",
            "--endpoint", cfg["endpoint"], "--batch-size", 1, "--warmup", 1,
            "--repeats", 1, "--skip-existing")
        residuals[split] = folder / f"aligned_{inv}_{rec}/dire"
    summary = []
    for seed in ([0] if a.smoke else cfg["seeds"]):
        model = out / f"seed{seed}"
        run("train_allocation.py", "--train", residuals["train"], "--val", residuals["val"],
            "--output", model, "--init", init, "--epochs", 1 if a.smoke else cfg["epochs"],
            "--batch-size", cfg["batch_size"], "--seed", seed, "--lr", cfg["learning_rate"])
        for split in ("test", "sdv1", "lsun_ldm"):
            folder = model / "evaluation" / split
            run("evaluate_allocation.py", "--dire", residuals[split], "--checkpoint",
                model / "best.pth", "--output", folder, "--threshold", cfg["threshold"])
            summary.append({"seed": seed, "split": split,
                            **json.loads((folder / "metrics.json").read_text(encoding="utf-8"))})
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
