# 📰 Fake News Detection System

An AI-powered machine learning application that classifies news articles using Natural Language Processing, TF-IDF Vectorization and Logistic Regression.

## Project Overview

The Fake News Detection System analyzes news headlines and articles to identify textual patterns associated with fake and real news.

The application provides classification results, model confidence scores, prediction probabilities and model evaluation visualizations through an interactive Streamlit interface.

## Features

- Fake and real news classification
- News headline and article input
- Text preprocessing using NLP
- TF-IDF feature extraction
- Logistic Regression classification
- Prediction confidence scores
- Confusion matrix visualization
- ROC curve visualization
- Interactive Streamlit dashboard
- Input validation

## Technologies Used

- Python 3.13.2
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit

## Dataset Information

Dataset: ISOT Fake and Real News Dataset

| Description | Records |
|---|---:|
| Original dataset | 44,898 |
| Cleaned dataset | 38,644 |
| Preprocessed dataset | 38,639 |
| Training records | 30,911 |
| Testing records | 7,728 |
| TF-IDF features | 5,000 |

Dataset link: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 98.05% |
| Precision | 97.73% |
| Recall | 98.73% |
| F1-Score | 98.23% |
| ROC-AUC | 99.75% |

Precision, recall and F1-score use Real News as the positive class.

## Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

## ROC Curve

![ROC Curve](results/roc_curve.png)

## Machine Learning Workflow

1. Dataset collection
2. Data cleaning
3. Text preprocessing
4. Training and testing split
5. TF-IDF vectorization
6. Logistic Regression training
7. Model evaluation
8. Model serialization
9. Streamlit application development

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/mohammedayz006/fake-news-detection.git
cd fake-news-detection
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

To retrain the model, download the dataset and place Fake.csv and True.csv inside a folder named dataset. Then run:

```bash
python train_model.py
```

## Limitations

This application classifies news based on learned textual patterns. It does not independently verify factual claims. Performance on the ISOT testing dataset may not generalize to current news, unfamiliar sources or other languages.

## Developer

**Mohammed Ayaz Hussain**

B.Tech CSE (Artificial Intelligence & Machine Learning)

GitHub: https://github.com/mohammedayz006

---

Developed as a Machine Learning internship project.