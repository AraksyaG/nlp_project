"""Step 1: sample 100 English sentences + Armenian references from FLORES-200 devtest.

Usage:
  python src/armenian/get_flores.py                 # downloads the official tarball
  python src/armenian/get_flores.py --local-dir PATH  # if you already have flores200_dataset/
Writes data/armenian/flores_sample.jsonl: {sent_id, flores_idx, src, ref}
"""
import argparse
import random
import tarfile
import urllib.request
from pathlib import Path

from common import DATA_DIR, ROOT, load_config, write_jsonl


def read_lines(base, split, lang):
    path = Path(base) / split / f"{lang}.{split}"
    if not path.exists():
        raise SystemExit(f"Not found: {path}")
    return path.read_text(encoding="utf-8").splitlines()


def main():
    cfg = load_config()["data"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-dir", help="Folder that contains dev/ and devtest/ subfolders")
    args = ap.parse_args()

    base = args.local_dir
    if not base:
        raw_dir = ROOT / "data" / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        tar_path = raw_dir / "flores200_dataset.tar.gz"
        if not tar_path.exists():
            print(f"Downloading {cfg['flores_url']} ...")
            urllib.request.urlretrieve(cfg["flores_url"], tar_path)
        extract_to = raw_dir / "flores200_dataset"
        if not extract_to.exists():
            with tarfile.open(tar_path) as tar:
                tar.extractall(raw_dir, filter="data")
        base = extract_to

    src = read_lines(base, cfg["split"], cfg["src_lang"])
    ref = read_lines(base, cfg["split"], cfg["tgt_lang"])
    assert len(src) == len(ref), "source/reference line counts differ"
    print(f"{len(src)} parallel sentences in {cfg['split']}")

    idx = sorted(random.Random(cfg["seed"]).sample(range(len(src)), cfg["n_sentences"]))
    rows = [
        {"sent_id": f"fl_{i:03d}", "flores_idx": j, "src": src[j], "ref": ref[j]}
        for i, j in enumerate(idx)
    ]
    out = DATA_DIR / "flores_sample.jsonl"
    write_jsonl(out, rows)
    print(f"Wrote {len(rows)} sentences to {out}")
    print("Example:", rows[0]["src"], "->", rows[0]["ref"])


if __name__ == "__main__":
    main()
