# FER2013 runs and results provenance

This repository contains **two different training runs**. Their numbers must **not** be mixed in the report or represented as the same experiment.

## Run A: Original Google Colab (24 November 2026)

- Full notebook: `notebooks/PUSL3123_Assessment2_NEW.ipynb`.
- Saved figures and evaluation records: `results/colab_2026_11_24/`.
- Original trained final model and webcam app: `webcam/selected_best_model.pt`, `webcam/webcam_app.py`, `webcam/model_config.json`.
- Selection: Baseline CNN (validation accuracy **55.3117%**, best checkpoint at epoch **10**).
- Final untouched test set: **7,178 images**; test accuracy **55.1268%**, macro precision **52.8623%**, macro recall **52.0153%**, macro F1 **52.0812%**. See `results/colab_2026_11_24/final_test_metrics.json`.
- Other model results are in the archived `model_comparison.csv`.

## Run B: Reproduced local Windows / VS Code (December 2026)

- Implementation: `src/dataset.py`, `src/models.py`, `src/training.py`, `run_experiments.py`, `compare_models.py`.
- Current local run comparison: `results/model_comparison.csv`.
- Current local epoch records: `results/*_history.csv` (when copied/committed from the local project).
- Current-run baseline selected checkpoint: `checkpoints/selected_best_model.pt` (excluded from Git due to `.gitignore`).
- Best-checkpoint baseline validation accuracy: **55.28%**, best checkpoint epoch **9**.
- New local run was trained separately; do not attach Run A test accuracy to Run B checkpoint.
- Use Run A's webcam app and model together. Do not silently substitute Run B weights into it when reporting Run A results.

## Notes

The `notebooks` file uses Google Colab paths and Google Drive, and the `src` code uses local `data/` paths. They are alternative execution environments, not an instruction to retrain both.

The `data/` folder is excluded from Git. Download the FER2013 train/test data through the university-provided source if reproducing the training. Images should be arranged as `data/train/train/<class>/...` and `data/test/test/<class>/...` for the local code.
