## Steps for Intent Classification with Logistic Regression

### 1. Import Libraries

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


### 2. Sample Dataset

data = {
    "text": [
        "Book me a flight to Delhi",
        "Play some music",
        "What's the weather in Vijayawada?",
        "Turn off the lights",
        "Schedule a meeting tomorrow"
    ],
    "intent": [
        "book_flight",
        "play_music",
        "get_weather",
        "control_device",
        "schedule_meeting"
    ]
}

df = pd.DataFrame(data)

### 3. Text Vectorization (TF-IDF)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["intent"]


### 4. Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


### 5. Train Logistic Regression Model

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


### 6. Evaluate Model

y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))


### 7. Predict New Intents

new_queries = ["Play some music", "Book a ticket to Mumbai"]
X_new = vectorizer.transform(new_queries)
predictions = model.predict(X_new)

for query, intent in zip(new_queries, predictions):
    print(f"Query: {query} --> Predicted Intent: {intent}")
