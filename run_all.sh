#!/usr/bin/env bash
# Reproduce every table and figure in the paper. CPU only, one core, about 15 minutes.
set -euo pipefail
python3 -m pip install -r requirements.txt
mkdir -p feats scores results figures
python3 fetch.py                        # MVTec AD pill + capsule with masks, not redistributed
for cat in capsule pill; do
  python3 harness.py feats "$cat" r18 192
  python3 harness.py feats "$cat" r18 256
  python3 harness.py score "$cat" r18 192 patchcore full
  python3 harness.py score "$cat" r18 192 padim full
  python3 harness.py score "$cat" r18 192 patchcore coreset01 0.1
  python3 harness.py score "$cat" r18 192 patchcore half 1.0 0.5
  python3 harness.py score "$cat" r18 192 padim half 1.0 0.5
  python3 harness.py score "$cat" r18 256 patchcore full
  python3 harness.py score "$cat" r18 256 padim full
done
python3 pot.py                          # classical reference (Tables 1 and 2)
python3 harness.py feats capsule w50 192
python3 harness.py score capsule w50 192 patchcore full
python3 harness.py score capsule w50 192 padim full
python3 seeds.py                        # Table 4
python3 localize.py                     # Table 5
python3 fig_localize.py                 # Figure 3
python3 report.py                       # Tables 1-3, Figures 1-2, all CSVs
echo "done: results/ and figures/"
