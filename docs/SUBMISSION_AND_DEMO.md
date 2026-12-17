
# Assessment 2 - Submission and Video Checklist

## Project Information

Module: PUSL3123 - AI and Machine Learning

Assessment: Assessment 2 - Facial Expression Recognition

Implementation environment: Windows, Visual Studio Code,
Python, PyTorch, and OpenCV.

This project uses the December 2026 locally trained CNN models.
The previous November 2026 Google Colab experiment is archived
separately and is not used for the current project results.

## 1. Implementation Report

Submit a group implementation report in PDF format
with approximately 3,000 words.

The report should include:

- FER2013 dataset description and preprocessing
- Baseline CNN architecture and training process
- Four model improvement experiments
- Model comparison and selection
- Final test evaluation and confusion matrix
- Real-time webcam application
- Discussion of limitations and improvements
- Individual group member contributions

The report must use results from the current local training run.

### Final Model Results

Selected Model: Baseline CNN

- Validation Accuracy: 55.28%
- Final Test Accuracy: 55.89%
- Macro Precision: 55.33%
- Macro Recall: 52.13%
- Test Images: 7,178

## 2. Source Code Submission

Submit a ZIP archive containing:

- Python source code for dataset preprocessing
- CNN model implementations
- Training and improvement experiments
- Model comparison and evaluation
- Real-time webcam application
- Selected trained CNN model
- README and dependency instructions
- Available experiment results and graphs

The source code is version-controlled using GitHub.

Repository:
https://github.com/madushanka78/PUSL3123-FER2013-Assessment2

The FER2013 dataset and local training checkpoints are
excluded from the GitHub repository.

## 3. Video Demonstration

Submit an MP4 video lasting 4-5 minutes.

The video should demonstrate:

1. Introduction to the FER2013 project
2. CNN architecture and model training explanation
3. Results of the four improvement experiments
4. Final model selection and evaluation results
5. Live webcam face detection
6. Facial expression predictions and confidence scores
7. Observed limitations and conclusion

All group members should participate in the presentation.

## 4. Run the Webcam Application

From the repository root on Windows, install dependencies:

    py -m pip install -r requirements.txt

Run the webcam application using the selected
December 2026 locally trained Baseline CNN model:

    py webcam/webcam_app.py

The application detects faces and displays the predicted
facial expression category with a confidence score.

Press Q to close the webcam window.

Ensure Windows camera permission is enabled.

Predictions are classifications of visible facial
expressions and do not determine a person's actual
emotional state.

## 5. Generative AI Declaration

Complete and sign the university's Generative AI Declaration.

The assessment brief identifies Assisted Work and lists
A1 (Idea Generation), A2 (Planning and Structuring),
and A4 (Language Refinement) as acceptable uses.

Because AI-assisted coding was involved, confirm its
acceptability with the module leader and accurately
declare the actual use of AI.

All group members must understand and be able to explain
the submitted implementation.

## 6. Final DLE Submission

The group must submit the required deliverables through
the university DLE:

- Implementation Report (PDF)
- Source Code (ZIP)
- Video Demonstration (MP4, 4-5 minutes)
- Signed Generative AI Declaration as an appendix

The GitHub repository link alone is not a replacement
for the required DLE submissions.

## 7. Video Privacy

Do not upload identifiable webcam recordings to a public
GitHub repository without permission.

Submit the demonstration video through the university's
approved DLE submission area.

## 8. Project Backups

The previous Google Colab experiment is backed up
separately in Google Drive.

The current local training checkpoints are also backed
up in Google Drive.

The final source code ZIP should be regenerated after
the final GitHub cleanup commit.
