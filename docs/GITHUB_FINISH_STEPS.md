# Finishing the GitHub repository

These files are a supplement to the existing public repository, not a replacement for its current `src/` and `results/` files.

1. Extract the downloaded `PUSL3123_GitHub_Finish_Pack.zip` **into** `Desktop\PUSL3123-FER2013-Assessment2`, so `notebooks/`, `webcam/`, `docs/`, and `results/colab_2026_11_24/` sit at the repository root.
2. From that folder's VS Code PowerShell terminal:

```powershell
git add notebooks/
git commit -m "docs: archive completed FER2013 Colab notebook"

git add results/
git commit -m "docs: add experiment histories and original evaluation figures"

git add webcam/
git commit -m "feat: add working webcam app and matching trained model"

git add docs/
git commit -m "docs: document results provenance and submission instructions"

git push origin main
git status
```

3. Inspect the repository on GitHub. Then package the tracked source tree for your university source-code deliverable:

```powershell
git archive --format=zip --output="$HOME\Desktop\PUSL3123_Assessment2_GitHub_Source.zip" HEAD
```

**Important:** Run these commands only after copying the add-on files into the correct Git repository. These commands will add new commits; they do not rerun training. If a commit reports 'nothing to commit', inspect `git status` and continue only after checking the expected files have already been included.
