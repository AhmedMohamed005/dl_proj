# Arabic Handwritten Character Recognition Using CNN

**Capital University — Faculty of Computers & Artificial Intelligence**  
**Deep Learning Course | Team execution handbook | Version 1.0**  
**Selected bonus: Gradio live demo**  
**Status:** Planning document; experiments and actual results must be completed by the team.

> **Goal:** Reimplement Wagaa et al.'s published CNN, train it on the independent Dhad handwriting dataset, compare it fairly with a simple baseline, and demonstrate the trained model in a small web application.
>
> **Academic integrity:** The course guidelines explicitly prohibit AI-generated implementation code and copying public implementations. This handbook is a study and planning aid, not a submitted implementation. Each member must write, test, understand, and commit their own work. Follow official documentation and the course materials. Do not copy this handbook verbatim into the assessed report without your own verification and analysis.

## Contents

1. [Project definition and registration](#1-project-definition-and-registration)
2. [Rubric and definition of done](#2-rubric-and-definition-of-done)
3. [Understand the reference paper](#3-understand-the-reference-paper)
4. [CNN architecture and mathematics](#4-cnn-architecture-and-mathematics)
5. [Dataset: Dhad](#5-dataset-dhad)
6. [Data preparation and leakage prevention](#6-data-preparation-and-leakage-prevention)
7. [Experiment design and baseline](#7-experiment-design-and-baseline)
8. [Training and reproducibility](#8-training-and-reproducibility)
9. [Evaluation and comparison](#9-evaluation-and-comparison)
10. [Bonus: Gradio demo](#10-bonus-gradio-demo)
11. [Repository and team workflow](#11-repository-and-team-workflow)
12. [Responsibilities and milestones](#12-responsibilities-and-milestones)
13. [Final written report](#13-final-written-report)
14. [Presentation and live demonstration](#14-presentation-and-live-demonstration)
15. [Discussion and viva preparation](#15-discussion-and-viva-preparation)
16. [Final submission checklist](#16-final-submission-checklist)
17. [References and decisions log](#17-references-and-decisions-log)

---

## 1. Project definition and registration

### 1.1 Registration information

| Form field | Proposed entry |
|---|---|
| Project title | Arabic Handwritten Character Recognition Using CNN on Dhad |
| Paper title | Improved Arabic Alphabet Characters Classification Using Convolutional Neural Networks (CNN) |
| Authors | Nesrine Wagaa, Hichem Kallel, Nédra Mellouli |
| Publication | Computational Intelligence and Neuroscience, 11 January 2022, Article 9965426 |
| Paper link | https://doi.org/10.1155/2022/9965426 |
| Free article | https://pmc.ncbi.nlm.nih.gov/articles/PMC8767385/ |
| New dataset | Dhad — A Children's Handwritten Arabic Characters Dataset for Automated Recognition |
| Dataset repository | https://github.com/daadturki1/Dhad/ |
| Intended dataset folder | https://github.com/daadturki1/Dhad/tree/main/Dhad_Dataset |
| Dataset publication | https://doi.org/10.3390/app14062332 |
| Main DL topic | CNN |
| Task | Supervised multiclass image classification |
| Team size | 6–7 students |
| Bonus selected | Demo app using Gradio |

### 1.2 What the system does

The system receives an image containing **one already isolated Arabic handwritten character** and predicts its identity among 29 letter classes. These images can represent different positional forms of the same letter. The system does not segment a word, transcribe paragraphs, translate text, or recognize all Arabic diacritics independently.

**Research question:** How does the Wagaa et al. CNN perform on an independently collected children's handwriting dataset (Dhad), relative to a simpler course CNN trained on exactly the same data?

**Secondary question:** What types of Arabic letters are frequently confused, and can the trained model recognize a user-provided character in a simple interactive demo?

### 1.3 Project boundaries

- **Required:** paper summary, independent dataset, preprocessing, faithful CNN reproduction, fixed train/validation/test split, training curves, baseline, evaluation, comparison, report, presentation, repository, individual commits.
- **Selected bonus:** a small working demo using your own trained weights. Dhad is also Arabic; confirm with your instructor whether this earns an additional bonus and whether bonuses stack. The grading image does not specify points or stacking rules.
- **Not required for our chosen bonus:** architectural improvements, three-seed bonus comparison, complex OCR, training a large pretrained model, or hosting a permanent public website.
- **Do not promise:** any particular accuracy, runtime, grade, or bonus mark before measuring or receiving instructor confirmation.

### 1.4 End-to-end workflow

```mermaid
flowchart TD
    A[Read paper and agree on experiment protocol] --> B[Inspect Dhad images and labels]
    B --> C[Freeze data split and label mapping]
    C --> D[Train simple baseline]
    C --> E[Train paper CNN]
    D --> F[Use validation for checks and selection]
    E --> F
    F --> G[Freeze models and evaluate test once]
    G --> H[Compare results and analyze mistakes]
    G --> I[Export trained model and preprocessing metadata]
    I --> J[Build Gradio demo]
    H --> K[Report, slides and defense]
    J --> K
```

This diagram describes the workflow, not implementation code.

---

## 2. Rubric and definition of done

Use the supplied grading screenshot as the team's acceptance checklist. The screenshot contains no numerical marks, so no grading weights are assumed here.

| Grading criterion | Evidence to prepare | Done when |
|---|---|---|
| Paper Summary (Task, Dataset, Model and Results) | Citation, research question, dataset table, Figure 3 explanation, hyperparameters, benchmark results | Team can explain the paper without reading from slides |
| New Dataset and Preprocessing | Dhad link, verified counts, sample grid, class histogram, image dimensions, split and preprocessing documentation | All data is independent of AHCD/Hijja and model inputs are reproducible |
| Model Implementation (Same as the Paper) | Model summary, architecture diagram, training configuration and documented adaptations | Four convolutions, two pooling layers, two hidden dense layers and output verified |
| Training (Data Split, Curves, Fixed Seeds) | Split manifests, seeds, training logs, accuracy and loss curves, runtime | No test-set tuning; another member can repeat the experiment |
| Baseline Model | Simple CNN architecture, training configuration and evaluation | Trained on the same data splits as the paper model |
| Results and Comparison with the Paper | Test metrics, per-class report, confusion matrices, comparison table, discussion | Measured Dhad results are clearly separate from published benchmarks |
| Report and Presentation | Written report, figures, slides, contribution table, cover sheet | Final claims are supported by sources or recorded experiment outputs |
| GitHub Repository (README, Commits) | Source files authored by members, requirements, instructions, attribution, history | Fresh environment smoke test succeeds and every member has meaningful commits |
| Bonus (Improvement / Arabic Dataset / Demo App) | Working Gradio interface, model artifact, example inputs, demo test evidence | Upload an image and obtain a real prediction from trained model |

**Priority order:** complete the eight core categories first. Demo work can be planned early and developed against a documented interface, but the final demo depends on an exported trained model.

---

## 3. Understand the reference paper

### 3.1 Research motivation

Arabic handwritten character recognition is harder than a clean digit-classification task because several letters share the same base shape and differ in dot number or location (ب، ت، ث; ج، ح، خ; د، ذ). Handwriting varies by writer, and the letter shape can change according to its position within a word. Children's writing introduces further inconsistencies.

The authors use a CNN to learn spatial features rather than manually coding the distinguishing characteristics of each letter. Their experiments study the architecture, choice of optimizer, regularization, and data augmentation. See the uploaded article, Sections 1–3 and Figure 2 (pp. 1–4).

### 3.2 Paper datasets (NOT the project training data)

| Property | AHCD | Hijja |
|---|---:|---:|
| Total samples | 16,800 | 47,434 |
| Training | 13,440 | 37,933 |
| Test | 3,360 | 9,501 |
| Classes | 28 | 29 |
| Writers | 60 adults | 591 children |
| Age | 19–40 | 7–12 |
| Input | 32 × 32 × 1 | 32 × 32 × 1 |

Source: paper §7.1 (p. 8), §2 (p. 2). The paper prints 4,434 for Hijja in §7.1, but its stated train/test totals sum to 47,434, matching §2. Record this typo rather than repeating the erroneous count. The 29th class is Hamza (ء). The paper also studies mixing AHCD and Hijja in §7.5; neither may be included in our new Dhad dataset.

### 3.3 Original experiment and results

| Experiment | AHCD test accuracy | Hijja test accuracy |
|---|---:|---:|
| Initial CNN, Adam | 96.66% | 88.46% |
| CNN, Nadam | 96.73% | 88.57% |
| Nadam + rotation and shifting | 98.48% | 91.24% |

Sources: Tables 4–5, pp. 11–12. The best augmentation combination is a 10° rotation and one-pixel shift (p. 12). The original paper also reports precision, recall, F1, ROC/AUC, and per-character metrics. Table 3 has a blank in the proposed model's Hamza row; do not invent missing class results. Use the exact aggregate values in Table 4 when comparing optimizers.

**Interpretation:** Nadam modestly improved accuracy before augmentation, and small geometric changes further improved the reported results. Hijja was substantially harder for the authors' model than AHCD. This is consistent with less regular children's handwriting, but the difference alone does not prove which factor caused it.

### 3.4 Reading assignment

| Location in paper | Team should understand |
|---|---|
| Abstract and §1 | Problem, contributions and best results |
| §3 and Figure 2 (pp. 3–4) | Recognition framework and optimization/augmentation components |
| §4 and Figure 3 (pp. 3–5) | Exact architecture and feature extraction/classification |
| §5 (pp. 5–7) | Feedforward, backpropagation, loss and optimizers |
| §6 (pp. 7–8) | Augmentation methods and their purpose |
| §7.1–7.3 (pp. 8–9) | Data sizes, evaluation, training configuration |
| Tables 3–5 (pp. 10–12) | Class metrics, optimizer comparison, augmentation results |
| §7.5 and §8 (pp. 12–14) | Limits of mixing, interpretation and future work |

---

## 4. CNN architecture and mathematics

### 4.1 Architecture from Figure 3

The figure on page 5 depicts four convolution layers, two max-pooling layers, flattening, two hidden fully connected layers of 1,000 units each, dropout after each hidden dense layer, and a Softmax output. The prose sometimes describes three hidden fully connected layers; Figure 3 shows two hidden dense layers plus the output. Follow the figure and document the interpretation.

The proposed implementation uses a 29-class output because Dhad has 29 classes. The figure's 28-unit output corresponds to AHCD; the original authors also evaluated 29-class Hijja.

**Dimension convention:** below, shapes are height × width × channels. The paper does not fully specify convolution padding for its proposed network. For planning purposes, the team is advised to explicitly choose `same` padding, convolution stride 1, pooling stride 2 and enabled biases. These are proposed reproducibility choices, not verified author settings. Document and review them before training.

| Step | Layer | Configuration | Output shape (same-padding assumption) | Trainable parameters |
|---:|---|---|---|---:|
| 0 | Input | Grayscale | 32 × 32 × 1 | 0 |
| 1 | Conv + ELU | 16 filters, 3 × 3 | 32 × 32 × 16 | 160 |
| 2 | Conv + ELU | 16 filters, 3 × 3 | 32 × 32 × 16 | 2,320 |
| 3 | Max pool | 2 × 2, stride 2 | 16 × 16 × 16 | 0 |
| 4 | Conv + ELU | 32 filters, 3 × 3 | 16 × 16 × 32 | 4,640 |
| 5 | Conv + ELU | 32 filters, 3 × 3 | 16 × 16 × 32 | 9,248 |
| 6 | Max pool | 2 × 2, stride 2 | 8 × 8 × 32 | 0 |
| 7 | Flatten | Vector | 2,048 | 0 |
| 8 | Dense + ELU | 1,000 units | 1,000 | 2,049,000 |
| 9 | Dropout | 0.6 | 1,000 | 0 |
| 10 | Dense + ELU | 1,000 units | 1,000 | 1,001,000 |
| 11 | Dropout | 0.6 | 1,000 | 0 |
| 12 | Dense + Softmax | 29 units | 29 | 29,029 |
| | **Total** | | | **3,095,397** |

The parameter total is calculated for the assumptions above, not reported by the authors. With `valid` convolutions (no padding), the spatial sequence would be 32 → 30 → 28 → 14 → 12 → 10 → 5, and the flatten vector would be 800 instead of 2,048, for 1,847,397 parameters under otherwise identical assumptions. Confirm the actual model summary before including any parameter number in the report.

### 4.2 How convolution works

A 3 × 3 filter moves across the image. At each location it forms a weighted sum of the corresponding input pixels or feature values and adds a bias. A filter can learn to respond to a stroke, edge, dot, curve or combinations of such features.

For an input spatial dimension N, kernel K, padding P and stride S, the standard output size (dilation 1) is:

**floor((N − K + 2P) / S) + 1**

For N = 32, K = 3, S = 1, P = 1, the output is 32. For P = 0, the output is 30.

A convolution with biases has `(kernel height × kernel width × input channels + 1) × output channels` parameters. The first layer therefore has `(3 × 3 × 1 + 1) × 16 = 160` parameters. Subsequent filters span all channels from the preceding layer.

### 4.3 Activation, pooling, flatten and dropout

- **ELU:** a nonlinear activation. Standard ELU returns x for positive x and α(exp(x) − 1) for nonpositive x. The paper's wording about turning negative values into 0.001 is not the standard definition. Use standard library ELU, record α, and note the discrepancy.
- **MaxPooling:** select the maximum in each local window. For example, a 2 × 2 region containing 1, 5, 2, 3 yields 5. A 2 × 2 window with stride 2 halves even spatial dimensions. Pooling lowers computation but can discard small handwriting details.
- **Flatten:** reshape feature maps into a vector without learning new weights.
- **Dense:** every output neuron combines all input features using trainable weights and a bias. The parameter count is `(input units + 1) × output units`.
- **Dropout(0.6):** randomly masks 60% of the relevant activations during training; disabled during inference. It combats overfitting. It does not permanently delete neurons.
- **Softmax:** turns 29 logits into a distribution summing to 1. The highest score determines the class prediction. Softmax scores are not guaranteed to be calibrated probabilities.

### 4.4 Training mathematics

For mutually exclusive classes, the standard categorical cross-entropy per sample is `−sum(y_i × log(p_i))`, equivalent to the negative log probability of the true class. If the true letter receives probability 0.8, its loss is approximately 0.223; if it receives 0.1, the loss is approximately 2.303. Lower is better. The paper names cross-entropy, although its printed equation is unclear; use the standard categorical loss appropriate to your label encoding. Integer labels require the sparse variant; one-hot labels require the categorical variant. Ensure the loss's logits/probabilities configuration matches the model output.

Forward propagation computes scores; the loss measures prediction error; backpropagation computes gradients; the optimizer uses those gradients to update weights. No manual character-specific feature rules are needed.

---

## 5. Dataset: Dhad

### 5.1 Published facts

Dhad was introduced by AlMuhaideb et al. (2024), Applied Sciences 14(6), 2332. Section 4 reports collection from Arabic-speaking schoolchildren aged 7–12 in Riyadh during 2019, covering all letter forms across 29 classes.

| Property | Published value |
|---|---|
| Initial collected samples | 55,587 |
| Samples used in reported split | 51,555 (sum of train, validation and test) |
| Difference | 4,032 between initial count and reported split |
| Classes | 29 (28 Arabic letters plus Hamza) |
| Preprocessed image size | 32 × 32 |
| Channels | One binary/grayscale channel in the CNN input |
| Training | 30,922 |
| Validation | 10,300 |
| Test | 10,333 |
| Approximate split ratio | 60% / 20% / 20% |

The paper reports the counts after dataset preparation; the actual files available in the downloaded repository must be audited. Do not automatically assume the downloaded count, split structure, image encoding or writer metadata exactly matches the publication. The exact download size has not been measured.

For intuition, 51,555 × 32 × 32 = 52,792,320 pixel values. If stored as uncompressed uint8, that is roughly **50.35 MiB**; as float32 tensors, roughly **201.39 MiB** excluding labels, overhead, and activations. Actual PNG/archive disk size depends on compression and file structure.

### 5.2 Why Dhad is valid for our assignment

The 2022 reference paper uses AHCD and Hijja, including a mixed-data experiment. The 2024 Dhad publication describes a newly collected dataset using a procedure similar to Hijja. This is a separate collection, not a renamed Hijja subset. Only the Dhad folder is intended for our project; the repository may also provide Hijja material. Verify the folder contents and exclude all Hijja data.

The original course requires a public new dataset for the same task, at least 1,000 images, and original image files rather than ready-made arrays. Dhad meets the intended task and sample count. Check the downloaded files and confirm the dataset was not used in your sections. Public availability does not automatically grant unlimited redistribution rights: review license terms before uploading images or weights.

### 5.3 What to produce during exploratory data analysis (EDA)

- [ ] Dataset version/source URL, access date and file manifest with path, class, split, and optionally writer ID and file hash.
- [ ] Total number of readable images, class counts, dimensions, channel types, pixel ranges and polarity (light letters on dark background or vice versa).
- [ ] Representative sample grid of each letter and its positional forms.
- [ ] Class distribution bar chart with numeric counts.
- [ ] Count of unreadable files, unexpected labels, duplicates, and excluded images with reasons.
- [ ] Inspect visually similar classes and faint dots; flag ambiguous labels without silently relabeling them.
- [ ] Determine whether writer IDs are provided. Do not infer writer identity from undocumented filename patterns.

**Dataset audit table to fill in:**

| Quantity | Expected/published | Observed locally |
|---|---:|---|
| Cleaned/split samples | 51,555 | TBD |
| Classes | 29 | TBD |
| Image shape | 32 × 32 × 1 | TBD |
| Corrupt or unreadable files | Not assumed | TBD |
| Exact duplicates | Not assumed | TBD |
| Actual download size | Not measured | TBD |
| Writer IDs available? | Not assumed | TBD |

---

## 6. Data preparation and leakage prevention

### 6.1 Recommended pipeline

1. Keep the downloaded original image files untouched and record their source/version. Work on derived data or metadata, not edits to the original dataset.
2. Check images are valid, determine channels and polarity, and verify labels from folder names or documentation. Create a single 29-class index-to-letter mapping and save it.
3. Remove or group exact duplicates before splitting. Inspect near-duplicates when practical. Preserve legitimate handwriting forms; do not remove difficult samples simply because the model might fail.
4. If official split files exist, verify them and assess whether they meet course rules. Otherwise create a reproducible 60/20/20 split. Prefer writer-disjoint splits if reliable writer metadata exists; if unavailable, use a fixed stratified image-level split and explicitly report the limitation. Check class coverage in each split.
5. Decode, convert to grayscale when needed, and resize only if necessary. Respect the polarity and image geometry. Dhad authors already applied cropping, resizing, smoothing, sharpening and binarization, so do not automatically repeat all those operations.
6. Normalize pixels consistently, ordinarily to [0,1] if the decoded input is 0–255. Check that normalization is not applied twice to already normalized values. Add the singleton channel dimension and use consistent dtype.
7. Apply any optional random augmentation only to training samples after splitting. Validation and test must use deterministic preprocessing with no random transformations.
8. Save split lists, preprocessing settings and class mapping for both models and the demo. Test that train, validation and test are disjoint.

### 6.2 Split decision

| Set | Purpose | Rule |
|---|---|---|
| Train | Learn model weights | Only set used for parameter updates and random augmentation |
| Validation | Select architecture/settings/checkpoint | May be inspected repeatedly; never used for weight fitting |
| Test | Final generalization estimate | Do not tune or select models based on it |

The example seed **42** and ratio **60/20/20** are proposed team choices. If using official splits, the actual counts may be different from a newly constructed stratified or group-disjoint split. Freeze the manifests once. For the two mandatory final models, run a single final evaluation phase after all choices are fixed. Reuse the identical held-out examples and mapping.

### 6.3 Dataset handoff contract

| Item | Agreed specification |
|---|---|
| Model input | Batch of grayscale 32 × 32 × 1 tensors (channel-last if Keras) |
| Input values | Float32 in [0,1], unless documented alternative |
| Labels | Integer IDs 0–28 or one-hot vectors of length 29; choose consistently |
| Class mapping | Saved artifact with all index-to-Arabic-letter mappings |
| Splits | Fixed manifests, one file assigned to one split only |
| Augmentation | Train only; none in initial reproduction and baseline |
| Data access | Original Dhad image files; never mix AHCD/Hijja |

If the images are already 32 × 32, avoid unnecessary resampling. For the demo, letter cropping must preserve dots; fit into a square with suitable margins and background, not stretch or crop blindly. Match the training distribution rather than assuming every photograph looks like Dhad.

---

## 7. Experiment design and baseline

### 7.1 Required models

| Model ID | Purpose | Architecture/setting |
|---|---|---|
| B1 | Simple course baseline | Proposed: two 3 × 3 conv layers (16 and 32 filters), ELU, pooling after each, flatten, one small dense layer (e.g., 64 units), 29-output Softmax |
| P1 | Faithful paper-model reproduction | Four conv layers, two max pools, two Dense(1000), ELU, dropout 0.6, 29-output Softmax, Adam |
| P2 (optional) | Reproduce paper's stronger training recipe on Dhad | Same P1 architecture, Nadam and small rotation/shift, only if time allows |

The baseline architecture is a proposal, not a paper claim. It should be simpler, course-approved and documented before test evaluation. A small CNN is recommended over an MLP because it still uses spatial features and gives a meaningful complexity comparison. For a controlled baseline comparison, use the same preprocessing, splits, batch size, epoch budget, checkpoint rule, and optimizer where feasible; explain any differences. No requirement to outperform either the baseline or the original paper, but investigate surprising outcomes.

### 7.2 Initial paper configuration

| Hyperparameter | Paper (§7.3) | Our initial plan |
|---|---|---|
| Optimizer | Adam | Adam |
| Learning rate | 0.001 | 0.001 |
| Batch size | 16 | 16 |
| Epochs | 40 | 40 (if runtime fits) |
| Loss | Cross-entropy | Standard categorical/sparse categorical cross-entropy, depending on labels |
| Activation | ELU | Standard ELU (α=1 proposed) |
| Dropout | 0.6 | 0.6 |
| Output | 28/29 depending on data | 29 |
| Conv padding and stride | Not fully specified | Same, stride 1 proposed |
| Pooling | 2 × 2 | 2 × 2, stride 2 |
| Framework | Keras/TensorFlow | Recommended Keras/TensorFlow |
| Runtime | Google Colab GPU used by authors | Free Colab/Kaggle GPU; benchmark locally |

The initial experiment is the core reproduction. Nadam + rotation/shift is another recipe from the paper, not a novel architecture improvement. Do not label it as your own improvement bonus. If you do not have time, omit P2 entirely and focus on B1, P1 and the demo.

### 7.3 Optional improvement bonus (not selected)

Only consider this if the full required project and demo are already stable and the team has time. The original guidelines require choosing the change on validation, comparing the same Dhad split, and running the original and modified model three times with different seeds, reporting averages. To claim beating the paper itself, the guidelines require running both on the paper's data too. Lower parameter counts or adding batch normalization are hypotheses, not guaranteed improvements. No such experiments are budgeted in this plan.

---

## 8. Training and reproducibility

### 8.1 Environment setup

The team should choose a single framework; Keras/TensorFlow is recommended to match the reference paper. A free GPU is intended for training; use CPU inference for the demo if practical. Record actual Python, framework, NumPy, image library and Gradio versions in `requirements.txt` or a documented environment. Do not hardcode versions until the team verifies compatibility.

Set and record seeds for all random libraries, the framework, split creation and shuffling. GPU nondeterminism can remain even with fixed seeds; record hardware and determinism settings. Keep one fixed seed for the mandatory runs; the three-seed rule applies to the improvement bonus.

### 8.2 Training order

1. Validate the dataset mapping and batches: correct shape, dtype, labels in range, no NaN values.
2. Run a tiny training-only smoke test for forward pass, loss and backpropagation. Check that a tiny subset can learn (with awareness that heavy dropout may slow memorization). This is a debugging step, not a test result.
3. Benchmark the main CNN on the intended free GPU for one or two representative full epochs, including validation. For 30,922 training images and batch 16, there are ceil(30,922/16) = 1,933 batches per epoch, approximately 77,320 updates over 40 epochs if all batches are kept.
4. Estimate full run time from measured epoch time, plus startup/checkpoint overhead. The guidelines say approximately two hours or less per training run; do not claim this is satisfied until measured. If the setup exceeds the budget, consider a larger batch size or a reproducible training subset, documenting the deviation and using the same subset for baseline comparison. Keep the held-out protocol intact.
5. Train B1 and P1 with the agreed fixed configuration. Save loss and accuracy for training and validation per epoch, checkpoint(s), wall-clock time and settings.
6. Before the final test, decide which checkpoint represents each run (e.g., lowest validation loss, selected during the 40-epoch run). If this differs from a final-epoch paper comparison, disclose the choice. Never choose using test accuracy.
7. Freeze model/configuration and run the final test evaluation. Export the chosen paper CNN for demo inference with its class mapping and preprocessing metadata.

### 8.3 Required run log

| Field | B1 | P1 | P2 if run |
|---|---|---|---|
| Data manifest/version | TBD | TBD | TBD |
| Random seed | TBD | TBD | TBD |
| Architecture and params | TBD | TBD | TBD |
| Optimizer and LR | TBD | TBD | TBD |
| Batch size / epochs | TBD | TBD | TBD |
| Augmentation | TBD | TBD | TBD |
| GPU and framework versions | TBD | TBD | TBD |
| Run duration | TBD | TBD | TBD |
| Validation checkpoint criterion | TBD | TBD | TBD |
| Selected epoch | TBD | TBD | TBD |
| Saved artifact ID/path | TBD | TBD | TBD |

### 8.4 Curves to save

For both models, plot training and validation accuracy versus epoch, and training and validation cross-entropy loss versus epoch. Label axes, model and split clearly. Retain underlying numerical logs, not just screenshots.

- Training improves but validation deteriorates: possible overfitting.
- Both curves remain poor: possible underfitting, incorrect data/labels, or optimization problems.
- Validation and training metrics can differ because dropout and augmentation operate during training; a higher validation score is not automatically leakage.

Do not use the test set to create epoch-by-epoch training curves, even though the original paper shows test curves. The college guidelines explicitly require validation-only tuning.

---

## 9. Evaluation and comparison

### 9.1 Required metrics

For multiclass single-label classification, accuracy = correct predictions / total examples. For a particular letter considered one-vs-rest:

- Precision = TP / (TP + FP): of the images predicted as this letter, what proportion are correct?
- Recall = TP / (TP + FN): of the images actually belonging to this letter, what proportion were recognized?
- F1 = 2 × precision × recall / (precision + recall).
- Macro F1 = mean of class-wise F1 scores, weighting each class equally. Weighted F1 weights by support. State which averaging scheme you use and report both if possible.
- Confusion matrix: rows = true labels, columns = predicted labels; produce 29 × 29 counts and optionally row-normalized proportions. Label axes clearly and keep class order consistent. Report precision/recall/F1 and support for every class; document handling of zero denominators.

The reference paper also reports ROC/AUC (Figure 9). To satisfy the course's paper-metrics rule, include multiclass ROC/AUC with a clearly documented one-vs-rest averaging convention (e.g., macro and micro) if computable from probability scores. The paper does not fully specify its averaging method; do not pretend that differently averaged AUC values are directly equivalent.

### 9.2 Final comparison table template (actual results only)

| Model / reference | Dataset | Test accuracy | Precision | Recall | F1 | Notes |
|---|---|---:|---:|---:|---:|---|
| Wagaa et al. Adam | AHCD | 96.66% | 96.75% | 96.67% | 96.67% | Table 4 |
| Wagaa et al. Adam | Hijja | 88.46% | 87.98% | 88.46% | 88.47% | Table 4 |
| Wagaa et al. Nadam | AHCD | 96.73% | 96.80% | 96.73% | 96.72% | Table 4 |
| Wagaa et al. Nadam | Hijja | 88.57% | 87.86% | 87.98% | 87.95% | Table 4 |
| Wagaa et al. Nadam + augmentation | AHCD | 98.48% | NR | NR | NR | Table 5 |
| Wagaa et al. Nadam + augmentation | Hijja | 91.24% | NR | NR | NR | Table 5 |
| Our B1 baseline | Dhad | TBD | TBD | TBD | TBD | Measured on frozen test set |
| Our P1 paper CNN | Dhad | TBD | TBD | TBD | TBD | Same test set |
| Our P2 if performed | Dhad | TBD | TBD | TBD | TBD | Optional, remove row if not run |

NR means not reported in the cited experiment table. TBD means not yet measured. Use the paper's reported averaging convention when known; label ours explicitly rather than assuming equivalence. Add an adjacent table of AUC, trainable parameters, training runtime and inference latency if measured. Dhad's 2024 dataset paper also reports a MobileNet benchmark, but this is optional background from a different model/protocol, not a mandatory reproduction target.

### 9.3 Discussion and error analysis

Compare P1 with B1 on Dhad first. Quantify the accuracy difference in **percentage points**, and compare F1, performance on minority classes, and runtime. If the larger CNN is worse, investigate rather than hiding it. Inspect the confusion matrix, locate the top confused pairs, and show examples with true label and prediction. Interpret possible reasons such as faint dots, similar shapes, letter position, insufficient representation, preprocessing, parameter count and overfitting; distinguish observed evidence from hypotheses.

Do not state that our CNN beat the 2022 paper merely because Dhad accuracy exceeds one of its published numbers. The datasets and evaluation protocols differ. Cross-dataset results are contextual benchmarks, while the two Dhad models provide the controlled comparison.

After seeing final test results, do not modify model settings and repeatedly retest to improve the score. Record limitations or future work instead.

## 10. Bonus: Gradio demo

### 10.1 Product concept

**Name:** Arabic Letter Recognizer  
**Audience:** Professor, teaching assistants, classmates, or someone trying isolated Arabic character recognition.  
**Core promise:** Upload one handwritten Arabic character and receive its predicted letter and ranked model scores.  
**Framework:** Gradio, a Python ML interface framework.  
**Model:** The exported, trained Dhad paper CNN (P1, or P2 if selected using validation before testing).

Do not train inside the application or substitute a third-party pretrained handwriting recognizer. The application is an inference interface to your own trained model.

### 10.2 Minimum viable demo (recommended)

The following is a **design sketch**, not a working model or an observed prediction:

```text
+------------------------------------------------------------------+
| Arabic Letter Recognizer                                        |
| Upload a handwritten Arabic letter to classify it.               |
+-------------------------------+----------------------------------+
| INPUT                         | MODEL PREDICTION                 |
|                               |                                  |
|       [Image preview]         |        ب                         |
|                               |        Baa                       |
| [Upload]   [Predict] [Clear]   |        92% model score            |
|                               |                                  |
| Optional: processed 32×32     | Top 3 predictions:              |
| preview                       | ب  92%   ت  6%   ث  2%           |
+-------------------------------+----------------------------------+
| Scope: one character only. Model scores are not calibrated.      |
| Model: Wagaa et al. CNN trained on Dhad                           |
+------------------------------------------------------------------+
```

The scores shown above are invented UI examples, not actual results. Replace them with the real model outputs. If you show only the top three, they need not sum to 100% because the other 26 classes may receive some probability mass.

| Feature | Priority | Acceptance criterion |
|---|---|---|
| Upload PNG/JPEG image | Must have | A valid image can be loaded and previewed |
| Predict button | Must have | Calls your trained CNN in inference mode |
| Predicted Arabic letter and readable name | Must have | Correct index-to-letter mapping is used |
| Top 3 scores | Should have | Sorted scores correspond to the model output |
| Preprocessed preview | Should have | Displays the actual input after 32 × 32 conversion |
| Clear/reset | Should have | Removes previous input/results cleanly |
| Example images | Should have | Include curated, labeled examples selected for demonstration, not used for tuning after test |
| Drawing canvas | Optional | Works with handwritten isolated letters and same preprocessing |
| Comparison toggle for B1/P1 | Optional | Only add if the mandatory demo is reliable |
| Full word OCR / webcam / login | Out of scope | Do not spend time on these for this assignment |

### 10.3 Inference contract

```mermaid
flowchart TD
    A[Upload one Arabic character] --> B[Validate image and decode]
    B --> C[Apply training-compatible polarity and crop with margins]
    C --> D[Resize to 32 by 32 and normalize]
    D --> E[Add channel and batch dimensions]
    E --> F[Load saved trained CNN and perform inference]
    F --> G[Obtain 29 output scores]
    G --> H[Use saved class mapping and rank predictions]
    H --> I[Display Arabic letter, scores and optional processed preview]
```

The training member must provide the demo member with:

| Artifact | What it contains |
|---|---|
| Trained model | Saved model or weights plus the exact architecture; e.g., a Keras model artifact |
| Class mapping | 29 index-to-letter entries, not guessed from alphabetical order |
| Preprocessing metadata | Shape, channels, polarity, scaling, resizing/cropping decisions |
| Training metadata | Model/run ID, dataset version, epoch and evaluation configuration |
| Environment | Tested dependencies needed to load and run the model |
| Smoke-test examples | Known images with expected output for integration checks |

The demo member should load the model once at app startup where practical. At prediction time the same preprocessing and class mapping must be reused. If the model emits logits rather than Softmax probabilities, convert them exactly once; if it already emits probabilities, do not apply Softmax again. Handle missing model files and invalid uploads gracefully. Do not save personal handwriting uploads by default.

### 10.4 What makes user photos harder than dataset images?

Dhad images are small, cropped and processed. A mobile photograph may have shadows, backgrounds, multiple characters, different polarity, and excessive blank space. A directly drawn character may have a different stroke width. These distribution shifts can produce incorrect predictions even when test accuracy is high.

Design the MVP around cropped, single-character images. Preserve disconnected dots when cropping; a largest-contour-only crop can lose the essential distinction between letters. Use a consistent background and suitable margins. Preview the processed image so you can diagnose bad preprocessing. Do not force a prediction for blank input, and warn that non-Arabic or multi-character inputs are outside scope. A high Softmax score is not proof that an out-of-distribution input is valid.

### 10.5 Demo validation plan

| Test case | Expected application behavior |
|---|---|
| Valid Dhad-style character | A real prediction and ranked scores appear |
| Same image through offline inference and app | Same preprocessing and prediction within numerical tolerance |
| Valid image of different size/channel type | Converted consistently to training input |
| Similar letters (ب، ت، ث or ج، ح، خ) | Shows the actual result, including mistakes |
| Blank or missing image | Friendly message; no misleading confident prediction |
| Invalid file | Error message rather than crashing |
| Rotated/camera/drawn example | Handles input; limitations acknowledged |
| Repeated predictions | Stable inference when the same input is supplied |
| Arabic labels in browser | Correct text rendering and mapping |
| Fresh machine/restarted app | Model loads and demonstration works without training |

Record these as pass/fail integration checks. Use validation or separately collected demonstration examples to debug the demo. Do not use the held-out test set to tune preprocessing or the model. Avoid cherry-picking examples to imply a false accuracy claim; a live-demo example is not a substitute for the test results.

### 10.6 Demo development order and launch

1. Read Gradio official quickstart, image input and label output documentation. Team members must author the implementation.
2. Agree on the interface/metadata contract while training is underway.
3. Build the upload-to-prediction path using the final model and deterministic preprocessing.
4. Add the Arabic label, top three scores, reset and processed preview.
5. Test on another member's machine or clean environment; record dependencies.
6. Add drawing support only if upload works reliably. Do not delay the submission for optional UI polish.
7. Rehearse the live demo on the presentation laptop. Prepare local example files, a saved model and a short backup recording or screenshots of the genuine running app.

A local app is sufficient unless the instructor requires online deployment. A temporary Gradio sharing link depends on a running process and internet access; do not rely on it for the defense. A public website is unnecessary. Document how to start the app in the repository README, and check that model weights are accessible without exposing private data or violating dataset/license terms.

**Bonus success definition:** The professor can provide one supported character image, your app preprocesses it, runs your trained Dhad CNN, and displays a real Arabic prediction. Your team can explain every step from input to output.

---

## 11. Repository and team workflow

### 11.1 Proposed repository structure

This is a suggested folder organization, not executable project code. Adapt it to the framework chosen by the team.

```text
arabic-handwriting-cnn/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/                  # agreed model/training settings
├── data/
│   └── README.md             # source URL, download and organization instructions
├── splits/                   # fixed train/validation/test manifests
├── notebooks/                # EDA and optional learning/experiment notebooks
├── src/
│   ├── data/                 # team-authored preprocessing and data pipeline
│   ├── models/               # baseline and paper CNN
│   ├── training/             # training/evaluation routines
│   └── inference/            # shared inference preprocessing and prediction
├── experiments/              # run configuration and logs
├── artifacts/                # model and mapping instructions or permitted artifacts
├── demo/                     # team-authored Gradio app
├── results/
│   ├── figures/
│   └── metrics/
├── tests/                    # data, model and demo integration checks
└── docs/                     # paper notes, report, slides and contribution records
```

Do not commit the entire dataset, secrets, credentials, huge checkpoints, caches or temporary environments without a clear reason and appropriate permissions. Keep reproducibility manifests and documentation. If model weights cannot reasonably be committed, provide an accessible artifact link or an agreed regeneration procedure, and verify the instructor can access it.

### 11.2 README required sections

| Section | Content |
|---|---|
| Project overview | Task, reference paper, Dhad dataset and scope |
| Research reference | Proper citation and DOI |
| Dataset | Link, verified counts, expected local folder structure and split instructions |
| Setup | Python/framework versions and environment requirements |
| Training | Actual commands written/tested by the team, seed and config |
| Evaluation | Actual evaluation commands, metrics and outputs |
| Results | Real comparison table, curves and confusion matrix links |
| Demo | How to obtain model artifact and launch the Gradio app |
| Limitations | Isolated letters, distribution shift, reproducibility assumptions |
| Contributions | Member names and specific responsibilities |
| Credits/license | Sources, dataset terms, dependencies and attribution |

### 11.3 Git collaboration rules

Use one repository owned by the team, with a stable default branch and member-specific feature branches or pull requests. Every member commits their own substantive contribution under their own account; do not add fake commits or have one person commit all files under different names. Keep commits small, descriptive, and connected to real work. Review one another's changes, particularly the shared data split and label mapping. Do not copy another team's code or an online notebook. Use official docs for learning and record any permitted author-code reading that resolves unspecified details.

Before merging training or evaluation changes, confirm model shapes, class mapping and split integrity. Before final submission, ask someone who did not write the setup instructions to follow the README from scratch and identify missing steps.

---

## 12. Responsibilities and milestones

### 12.1 Suggested allocation for seven members

| Role | Primary ownership | Deliverable / handoff |
|---|---|---|
| Member 1 — Team leader and paper | Paper analysis, rubric tracking, coordination | Summary, citations, architecture/settings agreement |
| Member 2 — Dataset | Download, audit, EDA, preprocessing and split | Shared data manifests, mapping and sample figures |
| Member 3 — Baseline | Simple CNN and baseline training | Model summary, run logs, checkpoint and metrics |
| Member 4 — Paper model | Faithful Figure 3 architecture | Verified model summary, parameter count, implementation notes |
| Member 5 — Training and reproducibility | GPU benchmark, P1 training, environment and checkpoint management | Trained model, curves, timing and settings |
| Member 6 — Evaluation and report | Final test metrics, comparison, error analysis | Tables, confusion matrices, report results and discussion |
| Member 7 — Demo and integration | Gradio upload/predict interface, compatibility checks | Working app, integration tests and demo instructions |

If there are six members, combine team leadership/paper work with report coordination or share training and evaluation duties. Each member should have a meaningful technical or documented research contribution and genuine commits; roles are not permission to ignore the other sections. Pair reviewers across roles. All members must understand the CNN, data and results because anyone may be asked any question in the viva.

### 12.2 Dependency gates (relative schedule)

No submission date was supplied; these are work stages, not official deadlines or promises about duration.

| Gate | Task | Must be true before continuing |
|---|---|---|
| G0 | Team kickoff | Paper/dataset pair confirmed, framework chosen, repository created, owners assigned |
| G1 | Data ready | Dataset audited; split and label mapping frozen; preprocessing contract agreed |
| G2 | Model readiness | Baseline and paper architectures reviewed; forward/backward smoke tests pass |
| G3 | Training complete | Full planned runs completed; validation-based checkpoints frozen; logs retained |
| G4 | Results complete | Final test performed under frozen protocol; figures and comparison reviewed |
| G5 | Demo complete | Model export works in app; integration tests and local rehearsal pass |
| G6 | Submission ready | Report, slides, cover sheet, README and repository reviewed; all members rehearse |

Paper analysis, EDA planning, repository setup and demo interface planning can proceed in parallel. Do not start final training until the data split and mapping are stable. Do not finalize results slides until the experiments are complete. If time becomes tight, drop P2 and optional drawing support first, not the baseline, evaluation or mandatory deliverables.

### 12.3 First team meeting agenda

- Confirm the paper and Dhad-only dataset choice.
- Choose framework, primary roles, reviewer assignments and repository owner.
- Decide padding/stride assumptions and baseline configuration; record decisions.
- Agree on data split policy, seed, preprocessing and shared label map.
- Assign dataset audit and runtime benchmark tasks; identify who controls final test evaluation.
- Set internal dates based on the actual instructor deadline.
- Assign demo ownership and agree on the trained model handoff.

Meeting outcome: every member leaves with a clear deliverable and knows which artifact they depend on.

---

## 13. Final written report

Follow the instructor's required report organization. Write the actual report after verifying sources and recording experiment results. Do not fill gaps with estimated scores.

| Section | What to write | Evidence to include |
|---|---|---|
| Cover sheet | Faculty, course, team number, names, IDs; use instructor template | Completed cover sheet |
| 1. Reference paper | Citation, problem, original datasets, CNN, training and reported performance | Dataset table, Figure 3 interpretation, paper results |
| 2. New dataset | Dhad source, collection, verified local counts, classes and split sizes | Source DOI, sample grid and class distribution |
| 3. Preprocessing | Actual processing steps, label encoding, seed, leakage safeguards | Pipeline diagram, before/after examples, split table |
| 4. Model | Paper architecture with dimensions, baseline, loss/optimizer, adaptations | Layer table, model summaries and paper-vs-ours settings |
| 5. Results | Dhad test results, reference results, metrics and learning curves | Comparison table, accuracy/loss curves, confusion matrix, per-class metrics |
| 6. Discussion | Explain differences, errors, training behavior, limits and runtime | Representative mistakes, measured evidence, hypotheses marked as such |
| 7. Contributions | What each person implemented, tested, documented and reviewed | Member table and links to meaningful commits/PRs |
| Bonus appendix/section | Gradio interface, inference path, tests, limitations | Genuine screenshots, setup steps and demo evidence |
| References | Original paper, dataset publication, dataset repository and official documentation used | Full citations and links |

Use clear captions and numbering for all figures/tables. Distinguish reported results from the 2022 paper, published dataset facts from the 2024 dataset paper, and your own experimentally measured outcomes. Explain any missing paper details (padding, ELU wording, class-count typo) and your choices. Never claim you replicated the original metrics exactly if you trained on Dhad rather than AHCD or Hijja.

Suggested title: *Reimplementation of a Published CNN for Arabic Handwritten Character Recognition on Dhad*. The main story is a reproduction ... (19 KB left)