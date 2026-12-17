# Original working webcam application

This folder preserves the working live webcam application and its **matching original Colab baseline model checkpoint** from November 2026.

From the repository root on Windows:

```powershell
py -m pip install -r requirements.txt
py webcam/webcam_app.py
```

Press Q to quit. `selected_best_model.pt` must remain in the same directory as `webcam_app.py` and `model_config.json`.

The webcam output is a prediction of visible facial expressions, not a definitive measurement of emotional state.
