# One LLM Doesn't Fit All: Instance-Aware Model Selection for Multi-LLM Complementarity in Generative Information Extraction

This repository contains the code and resources for the paper **"One LLM Doesn't Fit All: Instance-Aware Model Selection for Multi-LLM Complementarity in Generative Information Extraction"**.

---

## Repository Structure

The repository is organized as follows:

```plaintext
.
├── analysis_exp/          # Results analysis scripts and outputs
├── datas/                 # Datasets
├── eval/                  # Code for route model evaluation
├── llm_models/            # Pre-trained base LLMs
├── model_train/                 # Training code and scripts
├── trained_models/        # Checkpoints of trained models
└── README.md              # This file
```

### Directory Descriptions

1. **`analysis_exp/`**:

   - Contains scripts and notebooks for analyzing results.
2. **`datas/`**:

   - All datasets used in the paper.
3. **`eval/`**:

   - Predict and get final result of the route model.
4. **`llm_models/`**:

   - Houses pre-trained base LLMs used in the experiments.
   - Models are stored in a format compatible with the training pipeline.
5. **`model_train/`**:

   - Includes scripts and configurations for training models.
   - Supports various training strategies and hyperparameter configurations.
6. **`trained_models/`**:

   - Stores checkpoints of trained models.
   - Each checkpoint is labeled with the corresponding experiment ID and timestamp.

---

## Environment Configuration For SFT

| Package           | Version     |
| ----------------- | ----------- |
| `torch`         | 2.5.1+cu121 |
| `transformers`  | 4.51.3      |
| `datasets`      | 3.2.0       |
| `peft`          | 0.15.1      |
| `accelerate`    | 1.2.1       |
| `sentencepiece` | 0.2.0       |
| `llamafactory`  | 0.9.3.dev0  |
| `unsloth`       | 2025.3.6    |

## Environment Configuration For Model Inference

| Package           | Version      |
| ----------------- | ------------ |
| `torch`         | 2.6.0+cu124  |
| `xformers`      | 0.0.29.post2 |
| `datasets`      | 3.6.0        |
| `accelerate`    | 1.6.0        |
| `sentencepiece` | 0.2.0        |
| `vllm`          | 0.8.5.post1  |

## Usage

We use `14LAP` as an example, move to `datas/14LAP` first.

### Predicting of base llm

run `1_predict_opensource_fs.py` and `2_predict_closesource_fs.py` to get predict results of each llm model.

### Predicting of text type

run `2_predict_get_text_type_train.py` or `2_predict_get_text_type_test.py` to get each sample's text type. Then run `get_model_ability.ipynb` to get each model's ability on each dataset.

### Analysis of each dataset

Move to `analysis_exp`, run each `*.ipynb` to get three types of sample attribute.

### Data construction

Move to `datas/14LAP`, use `get_metric_and_train_datas.ipynb` to get train datas and use `get_metric_and_test_datas.ipynb` to get predict datas.

### Training

To train a model, move to the `model_train/mine/run_script` directory and run each script to train route llms.

### Predicting

Move to `eval` directory, run `start_pred.sh` to predict with a route llm.
