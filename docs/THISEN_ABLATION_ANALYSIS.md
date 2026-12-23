
# Task 2 - FER2013 Ablation Study Analysis

**Contributor: Thisen**

## 1. Purpose and Experimental Setup

The purpose of this ablation study was to investigate
how different modifications affect the performance of
a facial expression recognition CNN using FER2013.

Five configurations were compared:

- Baseline CNN
- Dropout CNN
- Data Augmentation CNN
- Batch Normalization CNN
- Reduced Learning Rate CNN

The experiments used a 10-epoch training budget,
a batch size of 64, Adam optimization and
CrossEntropyLoss.

Images were resized to 48 x 48 pixels, converted
to grayscale and normalized.

The original training dataset was divided into
90% training and 10% validation using stratified
sampling with a random state of 42.

A separate test dataset was reserved for final
evaluation.

The best checkpoint of each experiment was selected
using minimum validation loss. Final model selection
was based on the validation accuracy of these
saved checkpoints.

## 2. Experimental Results

| Model | Epoch | Train Acc (%) | Val Acc (%) | Val Loss | Gap (pp) |
|---|---:|---:|---:|---:|---:|
| Baseline | 9 | 64.01 | 55.28 | 1.2105 | 8.73 |
| Dropout | 10 | 54.07 | 53.95 | 1.2296 | 0.12 |
| Augmentation | 9 | 55.08 | 54.55 | 1.2019 | 0.54 |
| BatchNorm | 9 | 61.82 | 53.64 | 1.2091 | 8.18 |
| Learning Rate | 9 | 52.61 | 49.53 | 1.3091 | 3.08 |

The generalisation gap was calculated as:

Generalisation Gap = Training Accuracy - Validation Accuracy

Accuracy is expressed as a percentage, while the
generalisation gap is expressed in percentage points.

## 3. Interpretation of Each Experiment

### 3.1 Baseline CNN

The baseline achieved the highest selected-checkpoint
validation accuracy of 55.28%.

Its generalisation gap of 8.73 percentage points
suggests possible overfitting. However, it achieved
better validation accuracy than the four alternatives
under the tested conditions.

### 3.2 Dropout

The dropout model used a dropout rate of 0.5.

It achieved a validation accuracy of 53.95% and
a generalisation gap of only 0.12 percentage points.

Its validation accuracy was 1.32 percentage points
below the baseline.

Dropout is active during training but disabled during
validation. Therefore, the smaller gap alone does
not establish that overfitting was eliminated.

### 3.3 Data Augmentation

The augmentation experiment applied random horizontal
flipping with a probability of 0.5 and random rotation
within approximately plus or minus 10 degrees.

These transformations were applied to the training
dataset rather than the validation dataset.

The model achieved 54.55% validation accuracy and
a generalisation gap of 0.54 percentage points.

It also achieved the lowest validation loss of 1.2019
among the five saved checkpoints.

However, its validation accuracy was 0.73 percentage
points lower than the baseline.

Training accuracy was measured using augmented
images, so its generalisation gap should not be
directly compared with unaugmented experiments.

### 3.4 Batch Normalization

The Batch Normalization model achieved a validation
accuracy of 53.64% at its saved checkpoint, epoch 9.

At epoch 10, its validation accuracy increased to
54.65%. However, validation loss increased from
1.2091 to 1.2186.

Therefore, epoch 9 remained the selected checkpoint
because the checkpoint-selection criterion was
minimum validation loss rather than maximum accuracy.

### 3.5 Reduced Learning Rate

The learning rate was reduced from 0.001 to 0.0003.

This experiment achieved the lowest validation
accuracy of 49.53%, which was 5.75 percentage points
below the baseline.

The reduced learning rate may have required more
training epochs to reach better performance.
Additional experiments would be needed to confirm
this explanation.

## 4. Visual Analysis and Generalisation

### Validation Accuracy Comparison

![Validation Accuracy](../results/ablation_analysis/best_validation_accuracy.png)

The comparison shows that the baseline achieved
the highest validation accuracy, followed by data
augmentation, dropout, batch normalization and
the reduced learning rate experiment.

### Generalisation Gap Comparison

![Generalisation Gap](../results/ablation_analysis/generalisation_gap.png)

The baseline and Batch Normalization models
recorded larger training-validation accuracy gaps.

Dropout and augmentation produced smaller gaps,
but their different training conditions must be
considered when interpreting these results.

A smaller generalisation gap does not necessarily
indicate a better-performing model.

## 5. Final Model Selection

The Baseline CNN was selected because it achieved
the highest validation accuracy of 55.28% among
the saved checkpoints.

Although data augmentation achieved a slightly
lower validation loss, the final model-selection
criterion was validation accuracy.

The project reports a separate final test accuracy
of 55.89% for the selected baseline model.

This test result should not be confused with its
validation accuracy. Test accuracy was not used
to select the final model.

The other four configurations were not evaluated
on the test dataset as part of this analysis.

## 6. Limitations and Future Improvements

The experiments were limited to a 10-epoch
training budget and a single random seed.

Future improvements could include:

- Longer training schedules
- Experiments with additional learning rates
- Hyperparameter tuning
- Class-wise precision, recall and F1-score
- Confusion matrix analysis
- Multiple runs using different random seeds

These experiments could improve the reliability
and completeness of model comparisons.

## 7. Reproducibility and Individual Contribution

The existing training histories and project models
were provided by the project team.

My activities for this task included:

- Cloning the project repository.
- Creating the thisen-ablation-analysis branch.
- Running the provided analysis starter script.
- Comparing the generated CSV summary with
  the original model comparison results.
- Checking saved checkpoint selection.
- Applying and testing revised analysis code.
- Adding accuracy differences relative to the baseline.
- Generating updated comparison graphs at 300 DPI.
- Reviewing model performance and experimental limitations.

The existing models were not retrained or modified
during this task.

## 8. AI Assistance

ChatGPT assisted with code modifications,
indentation error correction, graph improvements,
results interpretation and drafting this analysis.

The analysis script was executed locally using
the project's existing CSV files.

## 9. Project Sources

- results/model_comparison.csv
- results/*_history.csv
- run_experiments.py
- src/dataset.py
- results/ablation_analysis/experiment_summary.csv
