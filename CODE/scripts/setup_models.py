"""Install the team's trusted DistilBERT ZIP without unsafe paths or silent overwrites."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def install(archive, root=ROOT):
    root = Path(root).resolve()
    allowed = {f"models/distilbert_{s}/{n}" for s in ("standard", "category") for n in (
        "model.safetensors", "config.json", "inference_config.json", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json", "vocab.txt")}
    records = []
    with zipfile.ZipFile(archive) as source:
        files = [entry for entry in source.infolist() if not entry.is_dir()]
        if len(files) != len(allowed) or {entry.filename for entry in files} != allowed:
            raise ValueError("Archive must contain exactly the two documented checkpoint folders/files")
        # Verify every destination and archive checksum before writing any model.
        for entry in files:
            target = (root / "DATA" / entry.filename).resolve()
            if not target.is_relative_to(root / "DATA/models"):
                raise ValueError("Unsafe archive destination")
            with source.open(entry) as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if target.exists():
                with target.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                        raise ValueError(f"Different model already exists at {target}; preserve it before installation")
            records.append({"path": "DATA/" + entry.filename, "bytes": entry.file_size, "sha256": digest})
        for entry in files:
            target = root / "DATA" / entry.filename
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open(entry) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    with Path(archive).open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {"source": "FengZhang PR #5: distilbert_models.zip",
                "url": "https://drive.google.com/file/d/1LslvdgwC4s97uyqjSQSyQocYM7XizB7L/view",
                "archive_sha256": archive_hash, "files": records}
    output = root / "EVALUATIONS/metrics/distilbert_artifacts.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print("Verified and installed both checkpoint folders; manifest:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    install(parser.parse_args().archive)
