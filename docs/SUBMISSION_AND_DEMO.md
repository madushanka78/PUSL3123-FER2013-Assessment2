# Assessment 2 submission and video checklist

Based on the provided PUSL3123 Assessment Brief 2026-27, Assessment 2:

1. Group implementation report (PDF, 3,000 words), prepared separately by the report team member. Reported numbers must match the specific run (see `RUNS_AND_RESULTS.md`).
2. Source code (ZIP): Python code for preprocessing, training, comparison/evaluation, real-time inference and an executable README/instructions. Archive this Git repository's tracked content after committing it.
3. Video demonstration: MP4 **4-5 minutes** showing live face detection and expression classification, CNN architecture and training explanation, experimental findings and why the final model was selected; **all group members should participate**.
4. Complete and sign the generative AI declaration. The brief limits the listed permitted Assisted Work uses to A1, A2 and A4. Since AI-assisted coding was involved, seek confirmation from the module leader about compliance and declare actual use accurately. Never misrepresent code authorship.
5. Submit required deliverables to university DLE. The GitHub link alone is not a substitute for the required DLE submissions.

## To run the archived webcam demo on Windows

Open a terminal in this repository root. Install dependencies:

```powershell
py -m pip install -r requirements.txt
```

Run the original app with its matching exported trained model:

```powershell
py webcam/webcam_app.py
```

Ensure Windows camera permission is enabled. Press Q to quit. Predictions are visible facial-expression classifications, not reliable statements about a person's inner emotions.

## Video privacy

Avoid adding video recordings of identifiable people to a public GitHub repository without their permission. Submit the required MP4 through the university-approved DLE submission location.
