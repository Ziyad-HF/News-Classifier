# News Classifier

Binary classification of news articles as real or fake, using TF-IDF features with Decision Tree and Naive Bayes models.

## Overview

The project classifies news articles as real or fake from their title, subject and body text. It was built for the GDSC ML Workshop final project, a Kaggle competition ([competition page](https://www.kaggle.com/competitions/gdsc-ml-workshop-final-project)). The workflow has two stages: data cleaning and exploration, then text preprocessing, TF-IDF feature extraction, model training with hyperparameter search, and prediction on the test set.

## Key Features

- Data cleaning: removal of duplicate and fully empty rows, dropping rows with a missing label, rebuilding missing IDs, and dropping the date column.
- Text cleaning: non-letter removal, lowercasing, NLTK tokenization and WordNet lemmatization, applied to the text, subject and title fields, which are then concatenated.
- TF-IDF vectorization limited to 1000 features.
- Decision Tree and Multinomial Naive Bayes classifiers tuned with `GridSearchCV`.
- Saved models and test-set predictions in `Results/`.

## Tech Stack

- Python, Jupyter Notebook
- pandas, NumPy, matplotlib, seaborn
- NLTK, TextBlob (imported; its spelling-correction step is commented out in the notebook)
- scikit-learn, joblib

## Repository Structure

```
.
├── preprocessing.ipynb          # data loading, exploration and cleaning
├── NLP & Modeling.ipynb         # text cleaning, TF-IDF, model training and evaluation
├── preprocessed_data/
│   ├── train_cleaned.csv        # cleaned training data
│   └── test_cleaned.csv         # cleaned test data
├── Results/
│   ├── best_model_DT.pkl        # tuned Decision Tree
│   ├── best_model_NB.pkl        # tuned Naive Bayes
│   ├── predicted_test_data_DT.csv
│   └── predicted_test_data_NB.csv
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/Ziyad-HF/News-Classifier.git
cd News-Classifier
pip install -r requirements.txt
```

The text-cleaning step uses NLTK tokenizer and lemmatizer resources. If they are not already installed:

```bash
python -m nltk.downloader punkt punkt_tab wordnet
```

## Usage

1. Place the competition files at `data/train.csv` and `data/test.csv` (the `data/` folder is git-ignored).
2. Run `preprocessing.ipynb` to clean the data. It writes `preprocessed_data/train_cleaned.csv` and `preprocessed_data/test_cleaned.csv`.
3. Run `NLP & Modeling.ipynb` to clean the text, build TF-IDF features, run the grid searches, and write the predictions and models to `Results/`.

```bash
jupyter notebook
```

## Data

The dataset comes from the Kaggle competition linked above. Each record has an `ID`, `title`, `subject`, `text`, `date` and a binary `class` label (the test set has no label). The raw files are not committed; the cleaned copies used by the modeling notebook are in `preprocessed_data/`. Refer to the competition page for the dataset terms.

## Results

| Model | Best hyperparameters | Validation accuracy (20% hold-out) |
|---|---|---|
| Decision Tree | criterion `entropy`, max_depth 20, min_samples_leaf 1, min_samples_split 2 | 0.9981 |
| Naive Bayes | alpha 0.1 | 0.9445 |

The Decision Tree was the best model, with an accuracy of 0.99925 on the test data and 1.0 on the training data. This result placed the team "Attack on Tensors" first in the Kaggle competition.

## Team / Credits

- [Ziyad El-Fayoumy](https://github.com/Ziyad-HF)
- [Hesham Hatem](https://github.com/Hesham942)
- [Engy Sherif](https://github.com/EngySherif)

## License

No license file is currently included in this repository.

## Contact

Ziyad ElFayoumy: [LinkedIn](https://www.linkedin.com/in/ziyad-el-fayoumy)
