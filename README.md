# sleepSPDmanifold

Reproducible analysis code for:

> **Cross-frequency envelope covariance and temporal averaging in longitudinal N2 sleep EEG matching**  
> Huang Tan, Wenling Ao, Yifei Ao, Rifeng Lin, Qianzhen Li, Guangqiang Yin  
> *Medical & Biological Engineering & Computing* (target journal)

The pipeline compares full covariance matrices against band-specific diagonal
variances on the SPD manifold of six-band log-envelope features, and evaluates
how temporal averaging (0.1–1.0 s) affects longitudinal subject identification
from baseline to follow-up N2 sleep EEG, a median of 5.20 years apart in SHHS. Sleep Cassette provides an adjacent-night evaluation.

## Repository layout

```
code/
  run_n2.py                  # single entry point; runs the full 23-step pipeline
  run_n2_supplement.py       # supplementary analyses launcher
  n2_prepare_raw.py          # EDF/XML screening, QC and epoch selection
  n2_age_matched.py          # age-stratified galleries and Fréchet means
  n2_*.py                    # analyses, controls, sensitivity checks
  audit_*.py                 # exclusion/guard audits and tables
  sleepedf_*.py              # external Sleep Cassette replication
  n2_manuscript_figures.py   # regenerates all manuscript figures
  requirements.txt           # pinned dependency versions
```

## Requirements

- Python 3.13.9 (assertions enabled — do **not** run with `python -O`)
- Pinned dependencies (see `code/requirements.txt`):

```
numpy==2.3.5
pandas==2.3.3
scipy==1.16.3
matplotlib==3.10.6
pyedflib==0.1.42
xlrd==2.0.2
```

## Data availability

The pipeline reads two datasets with different access conditions:

1. **SHHS** — [Sleep Heart Health Study recordings and visit data](https://sleepdata.org/datasets/shhs),
   available by application to the National Sleep Research Resource (NSRR).
   Expected layout under `--shhs`:

   ```
   shhs/polysomnography/edfs/shhs1/*.edf            # visit 1
   shhs/polysomnography/edfs/shhs2/*.edf            # visit 2
   shhs/polysomnography/annotations-events-profusion/shhs1/*.xml
   shhs/polysomnography/annotations-events-profusion/shhs2/*.xml
   shhs/datasets/shhs1-dataset-0.21.0.csv           # demographics
   shhs/datasets/shhs2-dataset-0.21.0.csv           # follow-up visit
   ```

   The pipeline asserts exactly **2,647 paired recordings**
   (intersection of visit-1 and visit-2 EDFs).

2. **Sleep-EDF Expanded v1.0.0** —
   [PhysioNet, DOI 10.13026/C2X676](https://doi.org/10.13026/C2X676).
   Expected layout under `--sleep-edf`:

   ```
   SC-subjects.xls
   sleep-cassette/SC*-PSG.edf
   sleep-cassette/SC*-Hypnogram.edf
   ```

## Running the analysis

Use the repository root as the working directory. Pass the **parent** of the
lowercase shhs folder to --shhs. Pass the folder containing SC-subjects.xls
and sleep-cassette to --sleep-edf. Use a new or empty output directory.
Replace the example paths with authorized local copies.

Linux

~~~bash
python -m pip install -r code/requirements.txt
python code/run_n2.py --shhs /data/SHHS --sleep-edf /data/sleep-edf-expanded --out data/full_run --workers 8
~~~

Windows PowerShell

~~~powershell
python -m pip install -r code/requirements.txt
python code/run_n2.py --shhs "D:/datasets/SHHS" --sleep-edf "D:/datasets/sleep-edf-expanded" --out data/full_run --workers 4
~~~

For a smoke test use --smoke 5 and a separate --out data/smoke. Both
dataset layouts are checked before the test. This screens the first five
paired IDs, processes eligible pairs and checks the Sleep Cassette worksheet.
Increase the sample if no pair qualifies. No cohort estimates are generated.

The full run writes 23 stage logs, run.json, a code snapshot, results and
figures under --out. Keep this directory private. It contains participant-level
information. To regenerate figures, run the copy of n2_manuscript_figures.py
in the completed run's code folder.

## Locating results

| Manuscript item | Files under results/ |
| --- | --- |
| Fig. 1 | Study schematic drawn by n2_manuscript_figures.py |
| Fig. 2 | n2_retrieval_curve.csv, n2_representation_summary.csv |
| Table 1 | n2_lead_duration_summary.csv (100 min, both leads and directions) |
| Fig. 3 and Table S5 | n2_envelope_contrasts.csv, n2_four_band_contrasts.csv |
| Fig. 4 and Table S2 | sleepedf_n2_summary.csv |
| Fig. 5 and window comparisons | n2_window_summary.csv, sleepedf_windows.csv (new100 for the 20-draw mean) |
| Fig. 6 and Table S11 | long_controls_summary.csv, n2_window_summary.csv, n2_envelope_contrasts.csv |
| Figs. S1–S3 | n2_lead_duration_summary.csv, n2_window_summary.csv, audit_n2_external.csv |
| Sections S2 and S7, Table S12 | n2_gallery_summary.csv, audit_n2_retrieval.txt, sc_window_loo_summary.csv |
| Graphical abstract | n2_window_summary.csv, n2_envelope_contrasts.csv |

The primary SHHS comparison uses 0.2-second averaging. Other windows are
exploratory. For Sleep Cassette, distinguish changes in full retrieval from
changes in the full-minus-diagonal gain.

## Reproducibility notes

The archived Linux run completed 23 stages using Python 3.13.9. Updated
graphics were rendered separately from existing outputs. Small floating-point
differences across BLAS implementations are possible. Record the Git commit
and retain run.json with the private outputs.

## License

MIT — see [LICENSE](LICENSE).

## Data use

SHHS and Sleep-EDF data are governed by their original data-use agreements;
this repository contains analysis code only, no recording data or participant
identifiers.
