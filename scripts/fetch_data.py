#!/usr/bin/env python3
"""Download the raw dataset (Davidson et al. 2017) and verify its checksum.

24,783 tweets hand-labelled by CrowdFlower workers into hate speech, offensive
language, or neither. The CSV ships the per-annotator vote counts, which this
repo uses for the label-noise analysis.
"""
from __future__ import annotations

import hashlib
import os
import sys
import urllib.request

URL = ("https://raw.githubusercontent.com/t-davidson/"
       "hate-speech-and-offensive-language/master/data/labeled_data.csv")
EXPECTED_SHA256 = "fcb8bc7c68120ae4af04a5b9acd58585513ede11e1548ebf36a5c2040b6f6281"
DEST = os.path.join("data", "raw", "labeled_data.csv")


def main() -> int:
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    if os.path.exists(DEST):
        with open(DEST, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        if digest == EXPECTED_SHA256:
            print(f"already present and verified: {DEST}")
            return 0
        print(f"checksum mismatch on existing {DEST}, re-downloading")
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, DEST)
    with open(DEST, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    print(f"sha256 {digest}")
    if digest != EXPECTED_SHA256:
        print("WARNING: checksum differs from the one this repo was built against", file=sys.stderr)
        return 1
    print(f"ok -> {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
