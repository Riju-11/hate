
# ============================================================
# HATEGUARD - THREE-CLASS HATE SPEECH DETECTION
# TF-IDF + LINEAR SUPPORT VECTOR MACHINE
# ============================================================


# ============================================================
# STEP 1: IMPORT LIBRARIES
# ============================================================

import re
import html
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.decomposition import TruncatedSVD

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# STEP 2: LOAD DATASET
# ============================================================

print("\n========== LOADING DATASET ==========")

df = pd.read_csv("C:\\Users\\ASUS\\Desktop\\fyp2\\labeled_data.csv", encoding="latin-1")

print("\nOriginal Dataset:")
print(df.head())

print("\nOriginal Dataset Shape:")
print(df.shape)

print("\nDataset Columns:")
print(df.columns.tolist())


# ============================================================
# STEP 3: DEFINE CLASS NAMES
# ============================================================

CLASS_NAMES = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither"
}

CLASS_LABELS = [0, 1, 2]

RANDOM_STATE = 42


# ============================================================
# STEP 4: REMOVE UNNECESSARY COLUMN
# ============================================================

df.drop(
    columns=["Unnamed: 0"],
    errors="ignore",
    inplace=True
)

print("\nUnnecessary columns removed.")


# ============================================================
# STEP 5: HANDLE MISSING VALUES and REMOVE DUPLICATE TWEETS
# ============================================================

print("\n========== MISSING VALUE ANALYSIS ==========")

print(df.isnull().sum())

original_rows = len(df)

df.dropna(
    subset=["tweet", "class"],
    inplace=True
)

print(
    "\nRows removed due to missing values:",
    original_rows - len(df)
)

duplicate_count = df["tweet"].duplicated().sum()

print("\nDuplicate Tweets:", duplicate_count)

df.drop_duplicates(
    subset=["tweet"],
    inplace=True
)

print("Duplicate tweets removed.")


# ============================================================
# STEP 7: CHECK AND CLEAN CLASS LABELS
# ============================================================

df["class"] = pd.to_numeric(
    df["class"],
    errors="coerce"
)

df.dropna(
    subset=["class"],
    inplace=True
)

df["class"] = df["class"].astype(int)

df = df[
    df["class"].isin(CLASS_LABELS)
].copy()

print("\n========== CLASS DISTRIBUTION ==========")

print(
    df["class"]
    .value_counts()
    .sort_index()
    .rename(index=CLASS_NAMES)
)


# ============================================================
# STEP 8: TEXT PREPROCESSING
# ============================================================

preprocessing_stats = {
    "URLs removed": 0,
    "Usernames removed": 0,
    "Retweet markers removed": 0,
    "HTML tags removed": 0,
    "Punctuation/special characters removed": 0,
    "Extra whitespace groups removed": 0
}


def clean_text(text, stats=None):

    # Convert text to lowercase and decode HTML entities
    text = html.unescape(str(text)).lower()
    # Remove URLs
    urls = re.findall(
        r"http\S+|www\S+",
        text
    )

    if stats is not None:
        stats["URLs removed"] += len(urls)

    text = re.sub(
        r"http\S+|www\S+",
        "",
        text
    )

    # Remove usernames
    usernames = re.findall(
        r"@\w+",
        text
    )

    if stats is not None:
        stats["Usernames removed"] += len(usernames)

    text = re.sub(
        r"@\w+",
        "",
        text
    )

    # Remove retweet markers
    retweets = re.findall(
        r"\brt\b",
        text
    )

    if stats is not None:
        stats["Retweet markers removed"] += len(retweets)

    text = re.sub(
        r"\brt\b",
        "",
        text
    )

    # Remove HTML tags
    html_tags = re.findall(
        r"<.*?>",
        text
    )

    if stats is not None:
        stats["HTML tags removed"] += len(html_tags)

    text = re.sub(
        r"<.*?>",
        "",
        text
    )

    # Remove punctuation and special characters
    punctuation = re.findall(
        r"[^\w\s]",
        text
    )

    if stats is not None:
        stats["Punctuation/special characters removed"] += len(
            punctuation
        )

    text = re.sub(
        r"[^\w\s]",
        "",
        text
    )

    # Remove extra whitespace
    extra_spaces = re.findall(
        r"\s{2,}",
        text
    )

    if stats is not None:
        stats["Extra whitespace groups removed"] += len(
            extra_spaces
        )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text

# Apply preprocessing
df["clean_tweet"] = df["tweet"].apply(
    lambda tweet: clean_text(
        tweet,
        preprocessing_stats
    )
)
# Remove empty cleaned tweets
empty_tweets = (df["clean_tweet"] == "").sum()

df = df[
    df["clean_tweet"] != ""
].copy()

# ============================================================
# STEP 10: DISPLAY CLEANED DATASET
# ============================================================

print("\n========== CLEANED TWEETS ==========")

print(
    df[["tweet", "clean_tweet"]].head(10)
)

df["class_name"] = df["class"].map(
    CLASS_NAMES
)


# ============================================================
# STEP 11: SAVE CLEANED DATASET
# ============================================================

df.to_csv(
    "C:\\Users\\ASUS\\Desktop\\fyp2\\cleaned_hate_speech_updated.csv",
    index=False,
    encoding="utf-8"
)

print("\nCleaned dataset saved successfully!")


# ============================================================
# STEP 12: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

# 12.1 Class Distribution

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="class_name",
    order=[
        "Hate Speech",
        "Offensive Language",
        "Neither"
    ]
)

plt.title("HateGuard - Class Distribution")
plt.xlabel("Categories")
plt.ylabel("Number of Tweets")

plt.tight_layout()
plt.show()


# 12.2 Tweet Length Distribution

df["tweet_length"] = df["clean_tweet"].apply(
    lambda x: len(x.split())
)

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="tweet_length",
    bins=30,
    kde=True
)

plt.title("HateGuard - Tweet Length Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()


# 12.3 Tweet Length by Class

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="class_name",
    y="tweet_length",
    order=[
        "Hate Speech",
        "Offensive Language",
        "Neither"
    ]
)

plt.title("HateGuard - Tweet Length by Category")
plt.xlabel("Categories")
plt.ylabel("Number of Words")

plt.tight_layout()
plt.show()


# ============================================================
# STEP 13: DEFINE FEATURES AND TARGET
# ============================================================

X = df["clean_tweet"]
y = df["class"]

print("\n========== FEATURES AND TARGET ==========")

print("Features:", X.shape)
print("Target:", y.shape)


# ============================================================
# STEP 14: SPLIT DATASET
# ============================================================

text_train, text_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining samples:", len(text_train))
print("Testing samples:", len(text_test))


# ============================================================
# STEP 15: TF-IDF VECTORIZATION
# ============================================================

tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english",
    sublinear_tf=True
)

X_train = tfidf_vectorizer.fit_transform(text_train)

X_test = tfidf_vectorizer.transform(text_test)

print("\nX_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)


# ============================================================
# STEP 16: CLASS BALANCING AND LINEAR SVM TRAINING
# ============================================================

print("\n========== CLASS BALANCING ==========")

print("Original Training Class Distribution:")

print(
    y_train.value_counts()
    .sort_index()
    .rename(index=CLASS_NAMES)
)

# Use class weighting to handle class imbalance

model = LinearSVC(
    C=0.1,
    random_state=RANDOM_STATE,
    max_iter=5000,
    class_weight="balanced"
)

model.fit(
    X_train,
    y_train
)

print("\nLinear SVM Model Training Completed!")

# Save the trained model and vectorizer

joblib.dump(
    {
        "vectorizer": tfidf_vectorizer,
        "model": model
    },
    "C:\\Users\\ASUS\\Desktop\\fyp2\\hate_speech_model.joblib"
)

print("\nModel saved successfully!")

print("Class Weights:", model.class_weight)

print("Learned Classes:", model.classes_)


# ============================================================
# STEP 17: PREDICT TEST DATA
# ============================================================

y_pred = model.predict(X_test)

print("\nTest predictions completed!")


# ============================================================
# STEP 18: MODEL EVALUATION
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    labels=CLASS_LABELS,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    labels=CLASS_LABELS,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    labels=CLASS_LABELS,
    average="macro",
    zero_division=0
)

print("\n======================================")
print("       HATEGUARD MODEL PERFORMANCE")
print("======================================")

print(f"Accuracy:          {accuracy * 100:.2f}%")
print(f"Macro Precision:   {precision * 100:.2f}%")
print(f"Macro Recall:      {recall * 100:.2f}%")
print(f"Macro F1-Score:    {f1 * 100:.2f}%")

print("======================================")


# ============================================================
# STEP 19: CLASSIFICATION REPORT
# ============================================================

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        target_names=[
            "Hate Speech",
            "Offensive Language",
            "Neither"
        ],
        zero_division=0
    )
)


# ============================================================
# STEP 20: CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=CLASS_LABELS
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        "Hate Speech",
        "Offensive Language",
        "Neither"
    ],
    yticklabels=[
        "Hate Speech",
        "Offensive Language",
        "Neither"
    ]
)

plt.title("HateGuard - Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")

plt.tight_layout()
plt.show()


# ============================================================
# STEP 21: NORMALIZED CONFUSION MATRIX
# ============================================================

cm_normalized = confusion_matrix(
    y_test,
    y_pred,
    labels=CLASS_LABELS,
    normalize="true"
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm_normalized,
    annot=True,
    fmt=".2f",
    cmap="Greens",
    xticklabels=[
        "Hate Speech",
        "Offensive Language",
        "Neither"
    ],
    yticklabels=[
        "Hate Speech",
        "Offensive Language",
        "Neither"
    ]
)

plt.title("HateGuard - Normalized Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")

plt.tight_layout()
plt.show()


# ============================================================
# STEP 22: TWO-DIMENSIONAL SVM DECISION BOUNDARY
# ============================================================

print("\nGenerating 2D SVM visualization...")

# Reduce TF-IDF features to two dimensions

svd = TruncatedSVD(
    n_components=2,
    random_state=RANDOM_STATE
)

X_train_2d = svd.fit_transform(X_train)

# Create a separate visualization model
# This is NOT the main model

visual_model = LinearSVC(
    random_state=RANDOM_STATE,
    max_iter=5000,
    class_weight="balanced"
)

visual_model.fit(
    X_train_2d,
    y_train
)

# Create plotting grid

x_min = X_train_2d[:, 0].min() - 0.5
x_max = X_train_2d[:, 0].max() + 0.5

y_min = X_train_2d[:, 1].min() - 0.5
y_max = X_train_2d[:, 1].max() + 0.5

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 250),
    np.linspace(y_min, y_max, 250)
)

grid_points = np.c_[
    xx.ravel(),
    yy.ravel()
]

# Predict the regions

Z = visual_model.predict(grid_points)

Z = Z.reshape(xx.shape)

# Plot decision regions

plt.figure(figsize=(11, 8))

plt.contourf(
    xx,
    yy,
    Z,
    alpha=0.25,
    cmap="viridis"
)

# Plot training samples

scatter = plt.scatter(
    X_train_2d[:, 0],
    X_train_2d[:, 1],
    c=y_train,
    cmap="viridis",
    edgecolors="none",
    alpha=0.45,
    s=15
)

plt.title(
    "HateGuard - 2D Linear SVM Decision Boundary"
)

plt.xlabel("SVD Component 1")
plt.ylabel("SVD Component 2")

colorbar = plt.colorbar(
    scatter,
    ticks=CLASS_LABELS
)

colorbar.ax.set_yticklabels([
    CLASS_NAMES[i] for i in CLASS_LABELS
])

plt.tight_layout()
plt.show()

print(
    "Explained variance by two SVD components:",
    round(
        svd.explained_variance_ratio_.sum() * 100,
        2
    ),
    "%"
)


# ============================================================
# STEP 23: CUSTOM TWEET PREDICTION
# ============================================================

def predict_tweet(tweet):

    cleaned = clean_text(tweet)

    if not cleaned:
        return {
            "prediction": "Please enter a valid tweet.",
            "scores": None
        }

    tweet_tfidf = tfidf_vectorizer.transform([
        cleaned
    ])

    prediction = model.predict(tweet_tfidf)[0]

    scores = model.decision_function(tweet_tfidf)[0]

    score_dict = {
        CLASS_NAMES[label]: float(score)
        for label, score in zip(
            model.classes_,
            scores
        )
    }

    return {
        "prediction": CLASS_NAMES[prediction],
        "scores": score_dict
    }


# ============================================================
# STEP 24: TEST WITH CUSTOM TWEET
# ============================================================

print("\n======================================")
print("       HATEGUARD CUSTOM TESTING")
print("======================================")

sample_tweet = (
    "I really appreciate your help and support"
)

result = predict_tweet(sample_tweet)

print("\nInput Tweet:")
print(sample_tweet)

print("\nPredicted Category:")
print(result["prediction"])

print("\nSVM Decision Scores:")
print(result["scores"])


# ============================================================
# STEP 25: DECISION SCORE VISUALIZATION
# ============================================================

if result["scores"] is not None:

    plt.figure(figsize=(9, 5))

    plt.bar(
        list(result["scores"].keys()),
        list(result["scores"].values())
    )

    plt.title("HateGuard - Linear SVM Decision Scores")
    plt.xlabel("Categories")
    plt.ylabel("Decision Function Score")

    plt.xticks(rotation=15)

    plt.axhline(
        y=0,
        linestyle="--",
        linewidth=1
    )

    plt.tight_layout()
    plt.show()


# ============================================================
# STEP 26: FINAL SUMMARY
# ============================================================

print("\n======================================")
print(" HATEGUARD MODEL DEVELOPMENT COMPLETED")
print("======================================")

print("Dataset:", len(df), "tweets")

print("Training Samples:", X_train.shape[0])

print("Testing Samples:", X_test.shape[0])

print("N-gram Range: Unigrams")

print("Classification: Three Classes")

print("Algorithm: Linear Support Vector Machine")

print("Balancing: Class Weighting")

print(f"Accuracy: {accuracy * 100:.2f}%")

print(f"Macro F1-Score: {f1 * 100:.2f}%")

print("\nHATEGUARD IS READY!")
