import joblib
import re
import string


# Load trained model
model = joblib.load("../fake_news_model.pkl")

# Load TF-IDF vectorizer
vectorizer = joblib.load("../tfidf_vectorizer.pkl")


def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r"http\S+|www\S+|https\S+",
        "",
        text
    )

    text = re.sub(
        r"<.*?>",
        "",
        text
    )

    text = re.sub(
        r"\d+",
        "",
        text
    )

    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


def predict_news(news_text):

    # Clean text
    cleaned_text = clean_text(news_text)

    # Convert text into TF-IDF
    text_tfidf = vectorizer.transform(
        [cleaned_text]
    )

    # Predict
    prediction = model.predict(
        text_tfidf
    )[0]

    # Convert label to readable result
    if prediction == 0:
        return "Fake News"
    else:
        return "Real News"


if __name__ == "__main__":

    news = input(
        "Enter the news article: "
    )

    result = predict_news(news)

    print("\nPrediction:", result)