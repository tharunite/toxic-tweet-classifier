# Data

Nothing here is committed. `scripts/fetch_data.py` downloads one CSV and checks its
SHA-256; `scripts/prepare.py` turns it into `data/processed/{train,val,test}.csv`.

Source: Davidson, Warmsley, Macy & Weber (2017), *Automated Hate Speech Detection and
the Problem of Offensive Language* (ICWSM). 24,783 English tweets, sampled by keyword
from a crowd-sourced hate-speech lexicon, then labelled by CrowdFlower workers into
`hate` (0), `offensive` (1) and `neither` (2).

The CSV ships the per-annotator vote counts (`hate_speech`, `offensive_language`,
`neither`), which is why the repo can measure accuracy against annotator agreement.

The text is genuinely hostile. It is not printed anywhere in this repo's outputs, and
`predictions.csv` files are git-ignored.
