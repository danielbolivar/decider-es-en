"""Download the base model and MASSIVE, and build the MASSIVE decision JSONL.

python scripts/prepare.py --root .local
"""
import argparse
import os
import shutil
import subprocess
import sys

from huggingface_hub import hf_hub_download, snapshot_download


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".local")
    a = ap.parse_args()
    ext, raw, built = (os.path.join(a.root, x) for x in ("ext", "data/raw/massive", "data/built"))
    for d in (ext, raw, built):
        os.makedirs(d, exist_ok=True)
    snapshot_download("intfloat/multilingual-e5-small", local_dir=os.path.join(ext, "e5-small"),
                      allow_patterns=["model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json",
                                      "sentencepiece.bpe.model", "special_tokens_map.json"])
    snapshot_download("TheREZOR/TinyDecide", local_dir=os.path.join(ext, "tinydecide"), ignore_patterns=["assets/*"])
    for loc in ("en-US", "es-ES"):
        for sp in ("train", "validation", "test"):
            p = hf_hub_download("AmazonScience/massive", f"{loc}/{sp}/0000.parquet", repo_type="dataset",
                                revision="refs/convert/parquet")
            shutil.copy(p, os.path.join(raw, f"{loc}.{sp}.parquet"))
    for sp in ("train", "validation", "test"):
        subprocess.check_call([sys.executable, "-m", "decider.data.massive", raw, sp, os.path.join(built, f"massive.{sp}.jsonl")])


if __name__ == "__main__":
    main()
