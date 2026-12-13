# Topic 2: unsupervised anomaly detection for pill and capsule inspection

Course project for Biomedical Industrial Systems, topic 2 (Automated visual inspection).
Compares a training-free classical detector, PatchCore and PaDiM on MVTec AD pill and capsule,
at image level and pixel level. Builds on CutPaste (Google Research, CVPR 2021,
DOI 10.1109/CVPR46437.2021.00954), used as a published reference and not re-run here.

## Reproduce everything

    bash run_all.sh

CPU only, one core, about 15 minutes. It installs pinned versions, downloads the data and the
defect masks, extracts features, scores every configuration over five seeds, runs the pixel-level
evaluation, and writes:

    results/metrics.csv        Table 1 (image AUROC, bootstrap CIs, AUPRC)
    results/paired.csv         Table 2 (paired bootstrap differences)
    results/by_defect.csv      Table 3 (AUROC within defect type)
    results/seed_variance.csv  Table 4 (five-seed spread)
    results/localization.csv   Table 5 (pooled and per-image pixel AUROC)
    results/tables.md          Tables 1-3 in markdown
    figures/fig1_main_auroc.png, fig2_by_defect.png, fig3_localization.png

Tables and figures come from the same CSV files, so a number in a figure is the number in the table.

## Data

MVTec AD, categories pill and capsule, CC BY-NC-SA 4.0, non-commercial research only. No image
is committed here. `fetch.py` pulls the two categories and their ground-truth masks from a public
mirror and writes `files.txt` and `masks.txt` with the exact file lists used. Cite Bergmann et al.,
IJCV 129(4):1038-1059, 2021, DOI 10.1007/s11263-020-01400-4.

## Files

    fetch.py        download images and masks, write the file lists
    harness.py      feature cache, image-level scoring, phase-only reference scores
    pot.py          classical reference for both categories
    seeds.py        five-seed spread of the stochastic configurations
    localize.py     pixel-level evaluation against the masks
    fig_localize.py qualitative localisation figure
    report.py       bootstrap CIs, paired bootstrap, per-defect breakdown, tables, figures
    run_all.sh      one command that regenerates every table and figure

## Determinism

Seeds are fixed: 0 for feature-channel subsets and coreset draws (plus 0-4 in `seeds.py`), 2024 for
bootstrap resamples, and 42 for nothing else. PatchCore without subsampling is deterministic.

## What is not here

CutPaste training (needs a GPU), the per-region overlap (PRO) localisation metric, and any claim
about behaviour on a real production line.

## Outputs included

The CSVs and the three figures from the run reported in the paper are in `results/` and
`figures/`, so a fresh `run_all.sh` can be diffed against them. `run_all.sh` overwrites both
directories.
