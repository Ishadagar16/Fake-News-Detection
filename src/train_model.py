import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from preprocess import load_and_preprocess_data


# Dataset path
DATA_PATH = "../data/news_dataset.csv"


# Load and preprocess data
(
    X_train,
    X_test,
    y_train,
    y_test,
    vectorizer
) = load_and_preprocess_data(DATA_PATH)


# --------------------------------------------------
# 1. Logistic Regression
# --------------------------------------------------

logistic_model = LogisticRegression(max_iter=1000)

logistic_model.fit(X_train, y_train)

logistic_pred = logistic_model.predict(X_test)

logistic_accuracy = accuracy_score(y_test, logistic_pred)
logistic_precision = precision_score(y_test, logistic_pred)
logistic_recall = recall_score(y_test, logistic_pred)
logistic_f1 = f1_score(y_test, logistic_pred)


# --------------------------------------------------
# 2. Decision Tree
# --------------------------------------------------

dt_model = DecisionTreeClassifier(
    random_state=42,
    max_depth=20
)

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

dt_accuracy = accuracy_score(y_test, dt_pred)
dt_precision = precision_score(y_test, dt_pred)
dt_recall = recall_score(y_test, dt_pred)
dt_f1 = f1_score(y_test, dt_pred)


# --------------------------------------------------
# 3. Random Forest
# --------------------------------------------------

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)
rf_precision = precision_score(y_test, rf_pred)
rf_recall = recall_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)


# --------------------------------------------------
# 4. Naive Bayes
# --------------------------------------------------

nb_model = MultinomialNB()

nb_model.fit(X_train, y_train)

nb_pred = nb_model.predict(X_test)

nb_accuracy = accuracy_score(y_test, nb_pred)
nb_precision = precision_score(y_test, nb_pred)
nb_recall = recall_score(y_test, nb_pred)
nb_f1 = f1_score(y_test, nb_pred)


# --------------------------------------------------
# Display Results
# --------------------------------------------------

print("\nMODEL PERFORMANCE")
print("=" * 70)

print("\nLogistic Regression")
print("Accuracy :", logistic_accuracy)
print("Precision:", logistic_precision)
print("Recall   :", logistic_recall)
print("F1 Score :", logistic_f1)

print("\nDecision Tree")
print("Accuracy :", dt_accuracy)
print("Precision:", dt_precision)
print("Recall   :", dt_recall)
print("F1 Score :", dt_f1)

print("\nRandom Forest")
print("Accuracy :", rf_accuracy)
print("Precision:", rf_precision)
print("Recall   :", rf_recall)
print("F1 Score :", rf_f1)

print("\nNaive Bayes")
print("Accuracy :", nb_accuracy)
print("Precision:", nb_precision)
print("Recall   :", nb_recall)
print("F1 Score :", nb_f1)


# --------------------------------------------------
# Select Best Model
# --------------------------------------------------

models = {
    "Logistic Regression": (
        logistic_model,
        logistic_accuracy
    ),
    "Decision Tree": (
        dt_model,
        dt_accuracy
    ),
    "Random Forest": (
        rf_model,
        rf_accuracy
    ),
    "Naive Bayes": (
        nb_model,
        nb_accuracy
    )
}


best_model_name = max(
    models,
    key=lambda name: models[name][1]
)

best_model = models[best_model_name][0]

print("\n" + "=" * 70)
print("Best Model:", best_model_name)
print("Best Accuracy:", models[best_model_name][1])


# --------------------------------------------------
# Save Model and Vectorizer
# --------------------------------------------------

joblib.dump(
    best_model,
    "../fake_news_model.pkl"
)

joblib.dump(
    vectorizer,
    "../tfidf_vectorizer.pkl"
)

print("\nModel saved successfully.")
print("Vectorizer saved successfully.")