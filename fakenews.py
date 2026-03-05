import numpy as np
import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


# Loading the dataset
df = pd.read_csv('news.csv')

# Get shape and head of data
df.shape
df.head()
labels = df['label']

# DataFlair - Split the dataset into train and test sets with a ratio of 80:20
text_train, text_test, labels_train, labels_test = train_test_split(df['text'], labels, test_size=0.2, random_state=7)

# DataFlair - Initialize a TfidfVectorizer and filtering out stop words and terms that appear in more than 70% of the documents
tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)

# DataFlair - creating tfidf_train and tfidf_test which are transformed train and test text data into tf-idf feature vectors
tfidf_train = tfidf_vectorizer.fit_transform(text_train)
tfidf_test = tfidf_vectorizer.transform(text_test)

# DataFlair - Initialize a PassiveAggressiveClassifier which aggresively learns and adjusts weights on misclassified examples
pac = PassiveAggressiveClassifier(max_iter=50)
pac.fit(tfidf_train, labels_train)

# DataFlair - Predicts on tfidf_test and calculates accuracy by comparing y_pred to labels_test 
#(y_pred being the predicitons on the tfidf_test set and labels_test being the targets)
test_pred = pac.predict(tfidf_test)
score = accuracy_score(labels_test, test_pred)
print(f'Accuracy: {round(score*100,2)}%')

# DataFlair - Build confusion matrix
print(confusion_matrix(labels_test, test_pred, labels=['FAKE','REAL']))
print(df.head())

# Getting User Input and vectorizing it
user_text = input ("Enter news article to verify: ")
user_tfidf = tfidf_vectorizer.transform([user_text])

# Predicting the user input
user_pred = pac.predict(user_tfidf)
user_confidence = pac.decision_function(user_tfidf)

print(f"\nPrediction: {user_pred[0]}")
print(f"Confidence Score: {user_confidence[0]:.4f}")

#Plotting Prediction Accuracy, Confidence Scores and Confusion Matrix

# Setting stiles for the plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15,5)

# Creating Subplots

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Plot 1: Accuracy Bar Plot
ax1 = axes[0]
accuracy_percent = score * 100
colors = ["#2ecc71" if accuracy_percent > 80 else "#e74c3c"]
ax1.bar(["Accuracy"], [accuracy_percent], color=colors, width = 0.2)
ax1.set_xlim(-0.5, 0.5)
ax1.set_ylim(0, 100)
ax1.set_ylabel("Percentage (%)", fontsize = 12)
ax1.set_title("Model Prediction Accuracy", fontsize = 14, fontweight = "bold")
ax1.text(0, accuracy_percent + 2, f"{accuracy_percent:.2f}%", ha='center', fontsize = 14, fontweight = "bold")

# Plot 2: Confusion Matrix Heatmap
ax2 = axes[1]
cm = confusion_matrix(labels_test, test_pred, labels=['FAKE', 'REAL'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2, 
            xticklabels=['FAKE', 'REAL'], yticklabels=['FAKE', 'REAL'],
            cbar_kws={'label': 'Count'})
ax2.set_ylabel('True Label', fontsize=12)
ax2.set_xlabel('Predicted Label', fontsize=12)
ax2.set_title('Confusion Matrix', fontsize=14, fontweight='bold')

# Plot 3: Confidence Score Distribution
ax3 = axes[2]
confidence_scores = pac.decision_function(tfidf_test)
fake_conf = confidence_scores[labels_test == 'FAKE']
real_conf = confidence_scores[labels_test == 'REAL']

ax3.hist(fake_conf, bins=20, alpha=0.6, label='FAKE', color='#e74c3c')
ax3.hist(real_conf, bins=20, alpha=0.6, label='REAL', color='#2ecc71')

ax3.set_xlabel("Confidence Score", fontsize=12)
ax3.set_ylabel("Frequency", fontsize=12)
ax3.set_title("Confidence Distribution", fontsize=14, fontweight="bold")
ax3.legend()

# Tightening Layout and Saving plot
plt.tight_layout()
plt.savefig("performance.png", dpi = 300, bbox_inches = "tight")
plt.show()