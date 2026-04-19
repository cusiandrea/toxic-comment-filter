# Toxic Comment Filter

Multilabel toxic comment classification project built in Colab Notebook with TensorFlow/Keras.

The notebook explores a strongly imbalanced text dataset, applies manual resampling, vectorizes user comments, and trains an LSTM-based neural network to predict six toxicity labels:

- `toxic`
- `severe_toxic`
- `obscene`
- `threat`
- `insult`
- `identity_hate`

## Project Goal

The objective is to build a model that can analyze a comment and return a binary multilabel prediction vector. A non-toxic comment is represented by all zeros, while toxic comments activate one or more labels depending on the type of abusive language detected.

## Main Workflow

The notebook covers the full pipeline:

1. Load the dataset from a public remote CSV source.
2. Explore class imbalance in toxic vs non-toxic comments.
3. Manually oversample minority toxic labels to reduce imbalance.
4. Build a balanced training dataset.
5. Vectorize text with `TextVectorization`.
6. Train an LSTM-based neural network for multilabel classification.
7. Evaluate the model with accuracy, classification report, and multilabel confusion matrices.
8. Test the model with a small inference helper function.

## Model

The final model is a simple recurrent architecture composed of:

- `Embedding`
- `LSTM`
- `Dense(6, activation="sigmoid")`

Loss function: `binary_crossentropy`  
Optimizer: `Adam` with learning rate `0.0001`

## Results

The final test performance is approximately:

- Test accuracy: `0.934`
- Test loss: `0.145`

Selected per-label metrics from the classification report:

| Label | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: |
| toxic | 0.95 | 0.96 | 0.95 |
| severe_toxic | 0.77 | 0.80 | 0.78 |
| obscene | 0.93 | 0.95 | 0.94 |
| threat | 0.93 | 0.80 | 0.86 |
| insult | 0.88 | 0.94 | 0.91 |
| identity_hate | 0.89 | 0.74 | 0.81 |

Aggregate metrics reported in the notebook:

- Micro average F1: `0.91`
- Macro average F1: `0.88`
- Weighted average F1: `0.90`

## Dataset

The notebook downloads the dataset directly from:

`https://s3.eu-west-3.amazonaws.com/profession.ai/datasets/Filter_Toxic_Comments_dataset.csv`


## Repository Structure

```text
.
|- README.md
|- requirements.txt
|- .gitignore
`- Toxic_comments_filter_portfolio.ipynb
```

## How To Run

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Launch Jupyter:

```bash
jupyter notebook
```

4. Open `Toxic_comments_filter_portfolio.ipynb` and run the cells in order.

