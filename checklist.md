# Arabic handwriting CNN checklist

The next training step is to record the shared run settings and validation checkpoint rule, then benchmark a Wagaa CNN epoch with validation on the intended training hardware.

### Paper and data

- [x] Select Wagaa et al. (2022) as the reference paper and Dhad as the project dataset.
- [x] Record the Dhad source, class counts, image dimensions, and preprocessing settings in the [preprocessing report](splits/dhad_preprocessing_report.json).
- [x] Save the [29-class label map](splits/dhad_class_map.json) and [fixed split manifest](splits/dhad_manifest.json). Exclude 15 exact duplicates that crossed splits.
- [x] Export and verify 25,532 training, 10,308 validation, and 10,333 test images. Record the steps in the [preprocessing notebook](notebooks/01_explore_dhad.ipynb).
- [ ] Make a sample image grid and a class distribution chart. Include examples of visually similar letters.
- [ ] Record whether writer IDs are available and what that means for checking overlap between splits.
- [ ] Write the paper summary covering the original datasets, Figure 3, training settings, and published results. Document the architecture choices the paper leaves open.

### Models and training

- [x] Set up TensorFlow and verify that the baseline notebook loads train and validation data and produces a `(16, 32, 32, 1)` input batch.
- [x] Define and compile the baseline CNN in the [baseline notebook](notebooks/02_train_baseline.ipynb). Record its verified model summary.
  - Output shapes: input `32 × 32 × 1`, first pool `16 × 16 × 16`, second pool `8 × 8 × 32`, flatten `2048`, hidden dense `64`, and softmax `29`. Total trainable parameters: `137,821`.
- [x] Run the baseline on one batch and check the prediction shape and loss. Restart with fresh weights and run one epoch with validation.
  - The batch produced `(16, 29)` predictions and a finite loss of `3.3674`. The one-epoch check completed with validation accuracy of `67.60%` and validation loss of `1.0398`.
- [x] Build the Wagaa CNN from Figure 3 with a 29-class output in the [Wagaa notebook](notebooks/03_train_wagaa.ipynb). Check its layer shapes and run a one-batch smoke test.
  - All layer shapes matched the architecture notes. The model has `3,095,397` trainable parameters. One batch produced `(16, 29)` predictions and a finite loss of `3.7094`.
- [ ] Record the seed, framework versions, hardware, settings, and validation checkpoint rule. Benchmark epoch time before committing to a full run.
- [ ] Train both models on the same frozen splits. Save run times, training and validation loss and accuracy curves, and the validation-selected checkpoints.

### Final evaluation

- [ ] Freeze both selected checkpoints, then evaluate them on the held-out test split.
- [ ] Record accuracy, per-class precision, recall, and F1, macro F1, and confusion matrices. Include multiclass ROC/AUC with its averaging method.
- [ ] Inspect the most confused letters and compare the two Dhad models using measured results. Label the published AHCD and Hijja scores with their datasets.

### Gradio demo

- [ ] Export the trained model and use the training preprocessing and class map in Gradio.
- [ ] Test image upload, Arabic predictions, and invalid inputs. Rehearse the demo and prepare a backup recording or screenshots.

### Report and submission

- [ ] Complete the setup instructions and dependencies. Have a teammate reproduce the setup and confirm everyone’s contributions are recorded.
- [ ] Finish the report and cover sheet with the source citations, model summaries, figures, results, limitations, and team contributions.
- [ ] Prepare presentation slides and rehearse the model, data, results, and demo explanations.
- [ ] Confirm the deadline, required files, submission method, and instructor access to the repository and model artifact.