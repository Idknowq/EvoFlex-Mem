"""Prepare the LoCoMo corpus, tokenizer and pinned CPU encoder without API credentials."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys
from urllib.request import urlopen

from project import ROOT, locomo_path, verify_source

sys.path.insert(0, str(ROOT / "src"))
from flexamem.bench.locomo.data import SHA256

URL = ("https://huggingface.co/datasets/KimmoZZZ/locomo/resolve/"
       "6e504a8184822c3b2bc1669d8cc8e05a2cfd0cb8/locomo10.json")


def prepare_data(target, source=None):
    if source:
        raw = source.read_bytes()
    elif target.exists():
        raw = target.read_bytes()
    else:
        with urlopen(URL, timeout=90) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected LoCoMo checksum. Supply the pinned file using --from-file.")
    if not target.exists() or source and source.resolve() != target.resolve():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    print("Verified LoCoMo", target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-file", type=Path, help="Use a local copy instead of downloading")
    parser.add_argument("--data-only", action="store_true", help="Skip the tokenizer and encoder")
    args = parser.parse_args()
    verify_source()
    prepare_data(locomo_path(), args.from_file)
    if not args.data_only:
        # Use ordinary HTTP by default so first-time setup also works on networks
        # where the optional Xet transport stalls during the weights download.
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
        from flexamem.llm import embed, tokens
        from huggingface_hub import snapshot_download
        snapshot_download(embed.NAME, revision=embed.REVISION,
                          allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model"])
        if not tokens.count("LoCoMo"):
            raise RuntimeError("Tokenizer initialization failed")
        print("Cached o200k_base and", embed.NAME, embed.REVISION)


if __name__ == "__main__":
    main()
