# GROUP41 - CENG313 Introduction to Data Science

**Group ID:** 41

## Project
Kaggle competition: [CSIRO - Image2Biomass Prediction](https://www.kaggle.com/competitions/csiro-biomass)

Goal: predict 5 biomass values in grams from pasture photos.
- Dry_Green_g, Dry_Dead_g, Dry_Clover_g, GDM_g, Dry_Total_g
- Metric: global weighted R². All image and target rows are scored together in grams. Weights: Dry_Total 0.5, GDM 0.2, the other three 0.1

## Team
| Name | Student ID | GitHub |
|------|-----------|--------|
| Bilgehan Akbaş | 23118080055 | BilgehanAkbas |
| Ömer Nuri Zaimoğlu | 23118080015 | OmerNuriZ |

## Data
- 357 training images, all 2000x1000 pixels
- Metadata such as State, Species, date, NDVI and Height is only in the training set, not in the test set
- The test set is hidden. Submissions are made through a Kaggle notebook

## How to Download the Data
The data is not stored in this repo. Because of the Kaggle rules and the file size, the `data/` folder is in `.gitignore`.
1. Open the competition page on Kaggle and accept the rules
2. Create a token under Kaggle → Settings → API
3. The first cells of each notebook download the data into `data/` with the Kaggle API:
   `kaggle competitions download -c csiro-biomass -p data`

## File Structure
- `assignment1_eda_baseline.ipynb`: Assignment 1. Problem definition, data overview (section 1), EDA (sections 2-9), preprocessing (section 9.1), baseline models, experiments and error analysis (sections 10-14), Kaggle submission and CV vs LB comparison (section 15), conclusion (section 16)
- `assignment2_solution.ipynb`: Assignment 2. Our improved solution and its comparison with the Assignment 1 baselines
- `kaggle_submission.ipynb`: the Kaggle submission notebook for B3. Internet is off on Kaggle, so the repo cannot be cloned there. That is why it holds an exact copy of the feature functions in `src/models.py`
- `kaggle_submission_a2.ipynb`: the Kaggle submission notebook for the final model of Assignment 2. It also runs with the internet off and holds a copy of the DINOv2 feature code
- `folds.csv`: 5-fold GroupKFold assignments, columns `image_path` and `fold`
- `src/data.py`: data loading, GroupKFold by State and date, random KFold, folds by State and by month
- `src/models.py`: B0, B2 and B3 models, cross-validation, ResNet50 and DINOv2 feature extraction and the model heads used in Assignment 2
- `src/utils.py`: global weighted R² metric, helper tables and the keep rule used in Assignment 2
- `src/__init__.py`: empty file that makes `src` a package
- `requirements.txt`: Python packages we use
- `submissions/`: Kaggle score screenshots

---

# Assignment 1: EDA and Baselines

## EDA Findings
- The data is clean. There are no missing, duplicate or negative values
- The Species label shows the main species, not the exact mix
- The targets are right-skewed. We first planned to train on the log1p scale, but the gram scale worked better in our experiments. See Results
- Total = Green + Dead + Clover and GDM = Green + Clover
- Location and season are mixed up with each other, so we use GroupKFold
- Green cover is related to GDM but it saturates on dense pastures
- The left and right halves of an image are very similar
- The hardest targets are Clover and Dead

## Approach
1. EDA: data quality, outliers, target distributions, metadata, images, season, green cover and left/right analysis
2. Preprocessing: one row per image, image resizing, StandardScaler
3. Baseline models: mean, color features + Ridge, pretrained CNN features + Ridge
4. Validation: 5-fold GroupKFold CV, weighted R²

## Results
5-fold GroupKFold with groups of State and Sampling_Date. Global weighted R² on out-of-fold predictions.
Details are in sections 10-15 of the notebook and the summary is in section 16.

| Model | Features | Target scale | alpha | CV weighted R² | Fold std |
|-------|----------|--------------|-------|----------------|----------|
| B0 | Training mean of each target | - | - | 0.230 | 0.055 |
| B2 | 15 color and cover features + Ridge | log1p | 100 | 0.336 | 0.108 |
| B2 | 15 color and cover features + Ridge | gram | 100 | 0.381 | 0.050 |
| B3 | 2048 ResNet50 features + Ridge | log1p | 1000 | 0.519 | 0.041 |
| **B3** | **2048 ResNet50 features + Ridge** | **gram** | **1000** | **0.531** | **0.084** |

Per-target R² for B3: Green 0.366, Dead 0.235, Clover 0.325, GDM 0.355, Total 0.402.

The weighted R² is higher than the per-target R² values. The metric scores all 5 targets together against one overall mean. The target means are very different, about 45 g for Total and about 7 g for Clover. So even B0, which learns nothing, gets 0.230 while its per-target R² values are about 0. The real reference point for our models is 0.230, not 0.

### Experiments
| Experiment | Result |
|------------|--------|
| Random KFold vs GroupKFold, B2 log1p | Random KFold gives 0.382 ± 0.007 over 5 seeds, GroupKFold gives 0.336. Random KFold inflates the score by 0.046. B0 shows no gap, 0.230 against 0.231, so the gap comes from the model recognizing the same place and date. |
| Predict 3 targets, add up GDM and Total | Much worse on the log1p scale. B2 drops from 0.336 to 0.196 and B3 from 0.519 to 0.365. Predictions turned back with `expm1` are below the mean and the error adds up. On the gram scale it is equal to the direct model. B2 0.380 against 0.381, B3 0.528 against 0.531. |
| log1p vs gram scale | The gram scale is better for both models. The metric measures squared error in grams, so predicting high biomass samples well matters a lot. |

### Error Analysis for B3
- The 6 worst predictions are all from NSW and all are far too low. True Total is 111-186 g and the prediction is 17-79 g. These 6 images cause 26% of the error.
- The model pulls its predictions toward the mean. Images in the top 25% by Total cause 63% of the error.
- A top-down photo does not show volume. Dense pastures look the same, and tall but sparse plants such as Phalaris and Lucerne are under-predicted.

## Kaggle Submission History
The competition is closed, so we made a late submission. The score screenshot is in `submissions/`.

| # | Date | Notebook | Model | CV weighted R² | Public LB | Private LB |
|---|------|----------|-------|----------------|-----------|------------|
| 1 | 11.11.2026 | `kaggle_submission.ipynb`, Kaggle version 2 | B3: ResNet50 + Ridge, gram, alpha=1000 | 0.531 | 0.43504 | 0.35464 |

**CV vs LB gap:** CV is 0.531, Public LB is 0.435 and Private LB is 0.355. The private score is measured on the larger part of the hidden test set, so it is more reliable. To understand the gap we scored B3 again with other CV setups:

| CV setup | B3 | B0 |
|----------|-----|-----|
| GroupKFold by State and date, the one we used | 0.531 | 0.230 |
| Leave-one-State-out, each fold holds out one whole State | 0.373 | 0.089 |
| GroupKFold by month | 0.536 | 0.212 |

When the model is tested on a State it has never seen, the score is very close to Private LB, 0.373 against 0.355. Splitting by month causes no drop. So the gap comes from location, not time. The hidden test set most likely comes from different places than the training set. Our CV was too optimistic because it keeps other dates from the same State in training. In Assignment 2 we choose models with leave-one-State-out CV. Code: notebook section 15.

## How to Run Assignment 1
1. Accept the competition rules on Kaggle and create a token under Settings → API
2. Open `assignment1_eda_baseline.ipynb` in Google Colab
3. Add the token to Colab Secrets as `KAGGLE_API_TOKEN`
4. Runtime → Change runtime type → GPU, needed for B3
5. Runtime → Run all. The data is about 1 GB and downloads automatically

---

# Assignment 2: Improved Solution

Notebook: `assignment2_solution.ipynb`

## Solution Idea
We start from B3, ResNet50 features with Ridge, and improve it step by step. Each idea targets a problem from Assignment 1.

| ID | Idea | Problem it targets |
|----|------|--------------------|
| H1 | Use less regularization so predictions spread out more | Predictions are pulled toward the mean |
| H2 | Use DINOv2 features instead of ResNet50 | High biomass, Dead and Clover are weak |
| H3 | Cut the image into more tiles to keep detail | High biomass is missed |
| H4 | Weight DINOv2 patches by their share of green pixels, our own idea based on the EDA | Soil and shadow count as much as plants |
| H5 | Try other models on top of DINOv2: SVR, Kernel Ridge and a small MLP | Ridge may be too simple |
| H6 | Predict Green, Dead and Clover, then add them up | Predictions should be consistent |
| H7 | Stretch predictions away from the mean with a correction learned inside CV, our own idea | Predictions are pulled toward the mean |
| H8 | Average the features of flipped copies of each image | Small data, noisy predictions |
| H9 | Try other frozen backbones: DINOv2 large and CLIP | A bigger or different model may see more |
| H10 | Predict Height and NDVI from the photo first, then biomass, our own idea | Height and NDVI are only in train but track biomass, Spearman 0.73 for Height and Total |
| H11 | Combine the best models, also per target | SVR is better on Clover, Ridge on Total |

Experiment Ek tests idea Hk. E0 is the Assignment 1 baselines scored again. After the experiments we compare the final model with Assignment 1 with plots and bootstrap confidence intervals, and add a learning curve, biomass heatmaps and an error gallery.

## Validation
1. **Main score:** leave-one-State-out CV. It was the closest to Kaggle private in Assignment 1, 0.373 against 0.355.
2. **Second score:** the GroupKFold from Assignment 1 (`folds.csv`).
3. We report both scores, each State and each target.
4. Hyperparameters such as alpha are chosen only on the GroupKFold.
5. **Keep rule:** a change stays if it adds at least 0.01 to the main score and at most one State drops by more than 0.01.

## Experiments
Global weighted R². The State columns are the score when that State is held out. The bold score is the model we build on. E7 and E8 scored a little higher, but they did not pass the keep rule.

| Step | Model | GroupKFold | Leave-one-State-out | NSW | Tas | Vic | WA |
|------|-------|-----------|---------------------|-----|-----|-----|----|
| E0 | B0 mean | 0.230 | 0.089 | -0.168 | -0.193 | 0.314 | -0.186 |
| E0 | B2 color + Ridge | 0.381 | 0.188 | -0.044 | -0.084 | 0.358 | 0.180 |
| E0 | B3 ResNet50 + Ridge | 0.531 | 0.373 | 0.149 | 0.261 | 0.573 | 0.047 |
| E1 | ResNet50, PCA 32 + Ridge, alpha=1000 | 0.492 | 0.338 | 0.101 | 0.227 | 0.512 | 0.107 |
| E2 | DINOv2 small + Ridge, alpha=100 | 0.700 | 0.591 | 0.483 | 0.375 | 0.723 | 0.656 |
| E2 | DINOv2 base + Ridge, alpha=1000 | 0.692 | 0.628 | 0.491 | 0.546 | 0.712 | 0.662 |
| E3 | DINOv2 base, 8 tiles at 448, alpha=1000 | 0.729 | **0.639** | 0.529 | 0.502 | 0.721 | 0.720 |
| E4 | + green-weighted pooling, alpha=1000 | 0.729 | 0.634 | 0.534 | 0.474 | 0.726 | 0.686 |
| E5 | 8 tiles at 448 + SVR, C=10 | 0.675 | 0.498 | 0.251 | 0.447 | 0.685 | 0.516 |
| E5 | 8 tiles at 448 + Kernel Ridge, alpha=0.001 | 0.673 | 0.493 | 0.213 | 0.481 | 0.682 | 0.578 |
| E5 | 8 tiles at 448 + MLP, alpha=10 | 0.717 | 0.614 | 0.562 | 0.415 | 0.639 | 0.648 |
| E6 | 8 tiles at 448, predict parts and sum them, alpha=1000 | 0.725 | 0.637 | 0.529 | 0.497 | 0.717 | 0.721 |
| E7 | 8 tiles at 448 + learned stretch | 0.726 | 0.642 | 0.546 | 0.482 | 0.721 | 0.727 |
| E8 | 8 tiles at 448 + flips, alpha=1000 | 0.731 | 0.645 | 0.529 | 0.529 | 0.732 | 0.701 |
| E9 | DINOv2 large, 8 tiles at 448, alpha=1000 | 0.726 | 0.600 | 0.480 | 0.462 | 0.657 | 0.759 |
| E9 | CLIP ViT-B/16, 8 tiles at 224, alpha=300 | 0.658 | 0.574 | 0.404 | 0.560 | 0.664 | 0.428 |
| E10 | 8 tiles at 448 + predicted Height and NDVI, weight=10 | 0.731 | 0.643 | 0.548 | 0.488 | 0.720 | 0.707 |
| E11 | blend of 8 models, equal weights | 0.733 | 0.627 | 0.484 | 0.536 | 0.726 | 0.688 |
| E11 | blend of 8 models, weights per target | 0.730 | 0.613 | 0.488 | 0.472 | 0.709 | 0.699 |

**Final model:** E3, DINOv2 base with 8 tiles at 448 and Ridge, alpha=1000. None of the changes after it passed the keep rule.

## Final Comparison with Assignment 1
Section 15 of the notebook. Global weighted R², the State columns are leave-one-State-out.

| Model | GroupKFold | Leave-one-State-out | NSW | Tas | Vic | WA |
|-------|-----------|---------------------|-----|-----|-----|----|
| B3, Assignment 1 | 0.531 | 0.373 | 0.149 | 0.261 | 0.573 | 0.047 |
| Final model | 0.729 | 0.639 | 0.529 | 0.502 | 0.721 | 0.720 |

- The final model is better on every State and every target. Clover is still the weakest target, with R² 0.022.
- The whole gain comes from two steps, DINOv2 base features in E2 and 8 tiles in E3.
- We resampled 30 groups of the same State and day 1000 times. The 95% interval of the gain is 0.178 to 0.352, and the final model is better in every resample.
- Predictions are still pulled toward the mean. For the highest quarter of Total the final model predicts 67.3 g on average, the true mean is 83.3 g.
- Learning curve, section 16. With 50 training images per fold the final model already gets 0.553, more than B3 with all images. Both curves still rise a little at the end.

## Kaggle Submission
Notebook `kaggle_submission_a2.ipynb`, section 19 of the main notebook. It trains the final model on all training images. The DINOv2 base weights come from the output of a separate Kaggle notebook, because the internet is off. The competition is closed, so this is a late submission. The screenshot is `submissions/late_submission_a2.png`.

| # | Date | Notebook | Model | GroupKFold | Leave-one-State-out | Public LB | Private LB |
|---|------|----------|-------|-----------|---------------------|-----------|------------|
| 1 | 11.11.2026 | `kaggle_submission.ipynb`, Kaggle version 2 | B3: ResNet50 + Ridge | 0.531 | 0.373 | 0.43504 | 0.35464 |
| 2 | 29.12.2026 | `kaggle_submission_a2.ipynb`, Kaggle version 1 | Final model: DINOv2 base, 8 tiles + Ridge | 0.729 | 0.639 | 0.65557 | 0.52836 |

**CV vs LB:** Private rises from 0.355 to 0.528. It is 0.111 below our main score, while in Assignment 1 the gap was 0.018. Private is also below the 95% bootstrap interval of the final model, 0.573 to 0.689. The hidden test set most likely holds places that are harder than our four States. Leave-one-State-out is still much closer to Private than GroupKFold, which is 0.201 above it.

## How to Run Assignment 2
**Main notebook in Colab:**
1. Accept the competition rules on Kaggle and create a token under Settings → API
2. Open `assignment2_solution.ipynb` in Google Colab
3. Add the token to Colab Secrets as `KAGGLE_API_TOKEN` and turn on notebook access for it
4. Runtime → Change runtime type → T4 GPU
5. Runtime → Run all. Allow Google Drive access when Colab asks, and tick every permission box

The first code cell clones this repo, so `src/` is loaded from GitHub. The data is about 1 GB and downloads automatically. Extracted features are saved to `MyDrive/ceng313_group41_features` in your Google Drive. The first run extracts all of them on the GPU and takes the longest. Later runs load them from Drive and finish much faster.

**Kaggle submission:**
1. Make a Kaggle notebook with the internet on and save the DINOv2 base weights to its output: `AutoModel.from_pretrained("facebook/dinov2-base").save_pretrained("/kaggle/working/dinov2-base")`. Run it with Save Version
2. Open a new notebook from the competition page and import `kaggle_submission_a2.ipynb`
3. Add Input → Your Work → Notebooks, and add the notebook from step 1
4. Set the accelerator to GPU T4 and keep the internet off
5. Save Version, then submit `submission.csv` from the competition page

---

## Progress Log
- 08.11.2026: Repo set up, data loading and pivot function added
- 08.11.2026: EDA finished: target distributions, metadata, images, season, green cover, left/right analysis
- 10.11.2026: Weighted R² metric and 5-fold GroupKFold by State and date added, `folds.csv` created
- 10.11.2026: Baseline models: B0 mean 0.230, B2 color features + Ridge 0.336
- 10.11.2026: Experiments: random KFold inflates the score by 0.046. Predicting 3 targets and adding them fails on log1p. The gram scale works better
- 10.11.2026: B3 pretrained ResNet50 features + Ridge, 0.531, best model
- 11.11.2026: Error analysis: the model under-predicts high biomass, the worst predictions are in NSW
- 11.11.2026: Kaggle submission notebook and first submission, B3, Public LB 0.43504, Private LB 0.35464
- 11.11.2026: Results and submission history added to the README. The CV vs LB gap comes from location
- 13.11.2026: Notebook section 15: leave-one-State-out and by-month CV compared with LB, B3 0.373 against Private LB 0.355
- 13.11.2026: Conclusion section 16 added to the notebook, with the reason for changing the log1p decision
- 13.11.2026: Notebook sections and README reorganized
- 16.12.2026: Assignment 2 notebook created. Recap of Assignment 1, plan and validation setup added
- 20.12.2026: README rewritten and organized by assignment
- 20.12.2026: E0: Assignment 1 baselines scored on both CVs. B2 on leave-one-State-out is 0.188
- 21.12.2026: E1: smaller alpha and PCA tested on ResNet50 features. Both are worse, B3 with alpha=1000 stays
- 22.12.2026: E2: DINOv2 features. Base gets 0.628 on leave-one-State-out against 0.373 for B3 and becomes the new reference
- 22.12.2026: E3: 8 tiles at 448 instead of 2 halves. Main score 0.639, the new reference
- 23.12.2026: E4: green-weighted pooling, our own idea. Main score 0.634, not kept
- 23.12.2026: E5: SVR, Kernel Ridge and MLP tried on the DINOv2 features. None beats Ridge
- 24.12.2026: E6: predict Green, Dead and Clover and add them up. Main score 0.637, not kept
- 24.12.2026: E7: stretch predictions away from the mean, our second own idea. Main score 0.642, below the keep rule
- 25.12.2026: E8: test-time flips. Main score 0.645, below the keep rule. Features are now cached in Google Drive
- 25.12.2026: E9: DINOv2 large and CLIP compared with DINOv2 base. Base stays the best
- 27.12.2026: E10: predict Height and NDVI from the photo first, our third own idea. Main score 0.643, below the keep rule. With the true values the main score falls to 0.043
- 27.12.2026: E11: blends of 8 models with equal weights and with weights per target. Both are worse on the main score, 0.627 and 0.613. The E3 reference is the final model
- 28.12.2026: Final model compared with B3 using plots and a bootstrap. The gain of 0.266 on the main score holds in all 1000 resamples
- 28.12.2026: Learning curve with 50, 100, 200 and all training images. The final model with 50 images beats B3 with all of them
- 28.12.2026: Biomass heatmaps: the final model scores each of the 8 tiles on its own. Tiles of the densest NSW image stay between 73 and 85 g against 186 g true
- 29.12.2026: Error gallery: errors by State and species and the 8 worst images. All 8 are predicted too little, and the worst 10% of images give 62% of the squared error on Total
- 29.12.2026: Kaggle late submission of the final model. Public 0.65557 and Private 0.52836, against 0.43504 and 0.35464 for B3
- 30.12.2026: Conclusion and references in section 20, and how to run Assignment 2
