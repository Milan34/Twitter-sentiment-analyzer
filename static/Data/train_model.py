import pandas as pd
import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "../Data/iphone14-query-tweets.csv")
SPAM_MODEL_PATH = os.path.join(BASE_DIR, "../models/spam_classifier.pkl")
SENTIMENT_MODEL_PATH = os.path.join(BASE_DIR, "../models/sentiment_classifier.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "../models/vectorizer.pkl")

# Load dataset
df = pd.read_csv(r'C:\Users\USER\PycharmProjects\TWITTER SENTIMENT ANALYZER\Data\iphone14-query-tweets.csv', encoding='latin1')

# Automatically infer columns
text_column = None
label_column = None

for col in df.columns:
    if df[col].dtype == 'object' and df[col].str.len().mean() > 20:  # Assuming text has longer average length
        text_column = col
    elif df[col].nunique() < 10 and df[col].dtype in ['int64', 'object']:  # Assuming labels are categorical
        label_column = col

if not text_column or not label_column:
    raise ValueError("Failed to automatically detect text and label columns. Please check the dataset.")

print(f"Detected text column: {text_column}")
print(f"Detected label column: {label_column}")

# Preprocessing
df[label_column] = df[label_column].astype(str).map({'positive': 1, 'negative': 0, 'spam': 2}).fillna(-1)
df.dropna(subset=[text_column, label_column], inplace=True)

X = df[text_column]
y = df[label_column]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Vectorization
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

# Model Training
model = MultinomialNB()
model.fit(X_train_vectorized, y_train)

# Evaluate
y_pred = model.predict(X_test_vectorized)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model accuracy: {accuracy * 100:.2f}%")

# Save models and vectorizer
os.makedirs(os.path.join(BASE_DIR, "../models"), exist_ok=True)

with open(SPAM_MODEL_PATH, "wb") as spam_file:
    pickle.dump(model, spam_file)

with open(SENTIMENT_MODEL_PATH, "wb") as sentiment_file:
    pickle.dump(model, sentiment_file)  # Same model handles both

with open(VECTORIZER_PATH, "wb") as vectorizer_file:
    pickle.dump(vectorizer, vectorizer_file)

print("Models and vectorizer saved successfully!")


