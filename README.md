# Frozen Foundation-Model Features for Three-Class Mammogram Classification

**Code companion to _Frozen Foundation-Model Features for Three-Class Mammogram Classification: A Multi-Center Benchmark of DINOv3, ConvNeXt and SwinV2 with Seven Classifiers_**

The study compares three frozen image encoders (DINOv3 ViT-7B/16, ConvNeXt-Base and SwinV2-B) and seven classifier heads for Normal, Benign and Malignant mammogram classification. This package provides five scripts for checking archived results or running a new experiment with the manuscript method. The study is a retrospective, image-level benchmark, not a clinically validated tool.


## Models benchmarked

Each of the three **frozen feature extractors** was paired with each of the seven **machine-learning classifiers** below, for **21 configurations**. The extractor converts a mammogram to an embedding; the classifier predicts Normal, Benign or Malignant from that embedding.

### Feature extraction

| Frozen encoder | Embedding size | CLI identifier |
| --- | ---: | --- |
| DINOv3 ViT-7B/16 | 4,096 | `dino` |
| ConvNeXt-Base | 1,024 | `convnext` |
| SwinV2-B | 1,024 | `swin` |

### Machine-learning classifiers

| Classifier | CLI identifier |
| --- | --- |
| Support Vector Machine | `SVM` |
| Multilayer Perceptron | `MLP` |
| Logistic Regression | `Logistic_Regression` |
| Extremely Randomized Trees (Extra Trees) | `Extra_Trees` |
| CatBoost | `CatBoost` |
| XGBoost | `XGBoost` |
| k-Nearest Neighbors | `K_NN` |


## Benchmark results

**Dataset split: held-out test (4,446 mammograms).** All 21 configurations were scored on the same saved test predictions; no results below are from training or validation splits. Within each encoder, rows are ordered by macro-F1.

Macro-precision, macro-recall, macro-F1 and macro-AUROC give equal weight to Normal, Benign and Malignant. Precision and recall were computed from the saved class decisions (undefined class precision is scored as zero). AUROC uses one-vs-rest probabilities.

| Frozen encoder | Classifier | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | Macro-AUROC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DINOv3 ViT-7B/16 | MLP | **85.40%** | **85.04%** | **82.44%** | **83.00%** | **96.74%** |
| DINOv3 ViT-7B/16 | Logistic Regression | 83.65% | 82.44% | 81.10% | 81.51% | 95.34% |
| DINOv3 ViT-7B/16 | SVM | 83.06% | 81.56% | 80.53% | 80.88% | 94.92% |
| DINOv3 ViT-7B/16 | k-NN | 82.01% | 81.12% | 79.01% | 79.60% | 94.88% |
| DINOv3 ViT-7B/16 | CatBoost | 81.71% | 80.60% | 78.99% | 79.41% | 94.53% |
| DINOv3 ViT-7B/16 | XGBoost | 80.93% | 79.38% | 77.85% | 78.22% | 94.36% |
| DINOv3 ViT-7B/16 | Extra Trees | 77.58% | 79.58% | 73.19% | 72.95% | 92.99% |
| ConvNeXt-Base | MLP | 83.51% | 82.01% | 81.11% | 81.41% | 96.12% |
| ConvNeXt-Base | SVM | 81.85% | 82.12% | 78.17% | 78.79% | 93.16% |
| ConvNeXt-Base | CatBoost | 80.86% | 79.50% | 78.00% | 78.39% | 93.62% |
| ConvNeXt-Base | Logistic Regression | 80.48% | 78.57% | 77.68% | 77.95% | 93.44% |
| ConvNeXt-Base | k-NN | 79.28% | 77.77% | 76.32% | 76.72% | 94.23% |
| ConvNeXt-Base | XGBoost | 77.49% | 75.62% | 74.01% | 74.21% | 91.73% |
| ConvNeXt-Base | Extra Trees | 76.29% | 79.53% | 71.51% | 70.64% | 91.66% |
| SwinV2-B | Logistic Regression | 80.27% | 78.29% | 77.36% | 77.62% | 92.76% |
| SwinV2-B | MLP | 81.62% | 84.17% | 77.21% | 77.46% | 95.82% |
| SwinV2-B | SVM | 79.94% | 78.87% | 76.68% | 77.05% | 93.02% |
| SwinV2-B | k-NN | 78.74% | 77.58% | 75.43% | 75.77% | 93.45% |
| SwinV2-B | CatBoost | 78.14% | 76.59% | 75.28% | 75.53% | 92.02% |
| SwinV2-B | XGBoost | 77.96% | 76.17% | 74.97% | 75.22% | 92.07% |
| SwinV2-B | Extra Trees | 73.91% | 77.39% | 69.39% | 68.42% | 91.07% |



## Package contents

| Script | Purpose |
| --- | --- |
| [`feature_extraction.py`](feature_extraction.py) | Extract frozen embeddings with local checkpoints; write feature arrays, ordered manifests and provenance. |
| [`hpo.py`](hpo.py) | Tune classifier heads with Optuna. The archived search route supports ConvNeXt; the fresh manuscript search supports symmetric CatBoost. |
| [`train.py`](train.py) | Fit one classifier using the supplied features and recorded settings. |
| [`inference.py`](inference.py) | Generate class probabilities and predictions from a trusted saved model. |
| [`validation.py`](validation.py) | Score predictions, check the archived cohort and reproduce optional archival statistics and figures. |



## Environment

Use Python 3.11 or later with compatible dependency builds.

- **Smoke test:** NumPy and Pillow.
- **Archive scoring:** NumPy and scikit-learn. The optional report outputs also use SciPy, Matplotlib, seaborn and Pillow.
- **Feature extraction:** PyTorch, torchvision for ConvNeXt/SwinV2, and a DINOv3-compatible Transformers build plus safetensors for DINOv3.
- **Tuning, fitting and inference:** Install the applicable dependencies for the chosen head. These scripts use scikit-learn, joblib, PyTorch, CatBoost, XGBoost and, for tuning, Optuna, packaging, threadpoolctl and tqdm. Use compatible PyTorch and torchvision builds if using CUDA.


