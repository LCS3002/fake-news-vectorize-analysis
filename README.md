# Fake News Detector

A machine learning classifier that detects fake news articles using TF-IDF vectorization and a Passive Aggressive Classifier.

## Features

- TF-IDF text vectorization with English stop word removal
- Passive Aggressive Classifier for binary classification (FAKE/REAL)
- Interactive prediction for user-submitted articles
- Visualization of model performance (accuracy, confusion matrix, confidence distribution)

## Dataset

This project uses the [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) from Kaggle.

**Setup:**
1. Download `news.csv` from the Kaggle link above
2. Place it in the project root directory

## Installation

```bash
git clone https://github.com/LCS3002/fake-news-detector.git
cd fake-news-detector
pip install -r requirements.txt
```

## Usage

```bash
python fakenews.py
```

The script will:
1. Train the model on the dataset (80/20 train/test split)
2. Display accuracy and confusion matrix
3. Prompt you to enter a news article for verification
4. Output the prediction (FAKE/REAL) with confidence score
5. Save a performance visualization to `performance.png`

## Tech Stack

- **scikit-learn**: TF-IDF vectorization, Passive Aggressive Classifier
- **pandas/numpy**: Data handling
- **matplotlib/seaborn**: Visualization

## License

MIT License - see LICENSE file for details.
