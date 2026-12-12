# BRAQ-Edge

Budget-constrained joint low-rank factorization and mixed-precision quantization for compact CNNs
(manuscript: `manuscript/BRAQ_Manuscript_V17.docx`).

> **Status:** code and evidence for the manuscript's claims plus a *seed-study kit* for the additional experiments listed in
> `experiments/PREREGISTRATION.md`. Author block, license and archive DOI still have to be completed by the authors (see "Before you publish").

## Layout
```
manuscript/        current manuscript (Word)
evidence/          claim register (every number -> source file), reference audit (DOIs), small evidence CSVs/JSON used by the checks
supplementary/     tables of the exploratory custom-network study (removed from the main paper)
experiments/
  PREREGISTRATION.md   commit this BEFORE running new experiments
  seedkit/             stats.py, hawq.py, runner.py, analyze.py, second_dataset.py
  tests/               tests for the pure-Python parts
notebooks/BRAQ_seed_study.ipynb   Colab driver for the experiments
scripts/verify_claims.py          recomputes headline numbers from the shipped CSVs (no GPU needed)
```

## Quick checks (no GPU)
```bash
pip install -r requirements.txt
python scripts/verify_claims.py               # headline numbers of the manuscript
python experiments/tests/test_seedkit.py      # statistics, cost model (reproduces 228 logged costs), ILP vs brute force
```

## Running the new experiments (Colab, GPU)
1. Put the original project (`braq` package, `braq_v2_operators.py`, `baseline_models.py`, `baseline_quantization.py`, FP32 checkpoint, split JSON) on Google Drive.
2. Open `notebooks/BRAQ_seed_study.ipynb`, set the paths in the first cell, run the **self-test** and the **smoke test** first.
3. Run the seed study, uniform 3/5-bit references and the HAWQ-style baseline; then the analysis cell.

**Tested here:** statistics, cost model, ILP, claim verification. **Not tested here (no GPU / pipeline data):** `runner.py` and the torch parts of `hawq.py`;
they were written against the interfaces read from the recovered notebooks, so run `--selftest` and `--smoke` before any long run.

## Before you publish
* **License:** choose one (see `LICENSE_CHOICE.md`) and add a `LICENSE` file.
* **Author block:** fill `CITATION.cff` and the manuscript title page.
* **Archive:** push to GitHub, create a release, connect it to Zenodo to obtain a DOI, and put the URL/DOI in the manuscript's "Data and code availability" statement (draft in `DATA_AND_CODE_AVAILABILITY.md`).
* **Environment:** run `pip freeze > requirements-lock.txt` inside the Colab runtime that produced the results and commit it.
* **Large files:** FP32 and QAT checkpoints are not in this repository; archive them separately (Zenodo/Drive) and list their SHA-256 hashes (see `evidence/data/frozen_test_registry.json`).
