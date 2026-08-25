# Fake-News-Detection
# Fake News Detection Using Machine Learning

## 1. Project Overview

Fake News Detection is a Machine Learning project that automatically classifies news articles as **Fake News** or **Real News**.

The system uses Natural Language Processing (NLP) techniques to convert news text into numerical features using **TF-IDF (Term Frequency-Inverse Document Frequency)** and then applies Machine Learning classification algorithms to identify whether a news article is fake or real.

The project compares multiple Machine Learning models and selects the model with the best accuracy for the final prediction system.

---

## 2. Objectives

The main objectives of this project are:

* Detect fake and real news automatically.
* Apply Natural Language Processing to news articles.
* Convert text data into numerical features using TF-IDF.
* Train multiple Machine Learning classification models.
* Compare model performance using evaluation metrics.
* Select the best-performing model.
* Save the trained model for future predictions.
* Provide a simple system for predicting new news articles.

---

## 3. Technologies Used

### Programming Language

* Python

### Libraries

* Pandas
* NumPy
* Scikit-learn
* Joblib
* Matplotlib

### Machine Learning Algorithms

* Logistic Regression
* Decision Tree
* Random Forest
* Multinomial Naive Bayes

### NLP Technique

* TF-IDF Vectorization

### Development Environment

* Jupyter Notebook
* Visual Studio Code
* Python IDLE or any Python-supported IDE

---

## 4. Project Structure

```text
Fake-News-Detection/
│
├── data/
│   └── news_dataset.csv
│
├── src/
│   ├── preprocess.py
│   ├── train_model.py
│   └── predict.py
│
├── fake_news_model.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
└── README.md
```

---

## 5. Description of Files

### data/news_dataset.csv

Contains the dataset used to train and test the Fake News Detection model.

The dataset contains news text and corresponding labels.

Example:

```text
text                                      label
------------------------------------------------
News article 1                            0
News article 2                            1
```

Where:

```text
0 = Fake News
1 = Real News
```

### src/preprocess.py

This file performs data preprocessing.

Main tasks:

* Load the dataset.
* Remove missing values.
* Clean news text.
* Convert text to lowercase.
* Remove URLs, numbers, punctuation and unnecessary spaces.
* Split the dataset into training and testing data.
* Convert text into numerical TF-IDF features.

### src/train_model.py

This file trains the Machine Learning models.

The following models are trained:

* Logistic Regression
* Decision Tree
* Random Forest
* Multinomial Naive Bayes

The models are evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score

The model with the best accuracy is selected and saved.

### src/predict.py

This file is used to predict whether a new news article is fake or real.

It:

1. Loads the saved Machine Learning model.
2. Loads the saved TF-IDF vectorizer.
3. Cleans the input news.
4. Converts the news into TF-IDF features.
5. Makes the prediction.
6. Displays the result.

### fake_news_model.pkl

This file contains the trained Machine Learning model selected as the best-performing model.

### tfidf_vectorizer.pkl

This file contains the trained TF-IDF vectorizer used to convert news text into numerical features.

### requirements.txt

Contains the Python libraries required to run the project.

---

## 6. Machine Learning Workflow

The overall workflow of the project is:

```text
Dataset
   |
   v
Data Cleaning
   |
   v
Text Preprocessing
   |
   v
Train-Test Split
   |
   v
TF-IDF Vectorization
   |
   v
Machine Learning Models
   |
   +-----------------------+
   |                       |
   v                       v
Logistic Regression    Decision Tree
   |                       |
   +-----------+-----------+
               |
               v
        Random Forest
               |
               v
        Naive Bayes
               |
               v
       Model Evaluation
               |
               v
        Best Model
               |
               v
        Save Model
               |
               v
      New News Article
               |
               v
          Prediction
               |
               v
     Fake News / Real News
```

---

## 7. Data Preprocessing

The news articles are cleaned before training.

The preprocessing steps include:

1. Converting text to lowercase.
2. Removing URLs.
3. Removing HTML tags.
4. Removing numbers.
5. Removing punctuation.
6. Removing unnecessary spaces.
7. Removing English stop words during TF-IDF vectorization.
8. Converting the cleaned text into numerical TF-IDF features.

---

## 8. TF-IDF Vectorization

Machine Learning algorithms cannot directly process raw text.

Therefore, TF-IDF is used to convert news articles into numerical feature vectors.

TF-IDF gives importance to words based on how frequently they appear in a document and how common they are across the complete dataset.

The project uses:

```python
TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)
```

The vectorizer is fitted only on the training data and then used to transform the testing data.

---

## 9. Machine Learning Models

### Logistic Regression

Logistic Regression is used as a classification model to determine whether a news article belongs to the Fake News or Real News class.

### Decision Tree

Decision Tree creates a tree-like structure of decisions based on the extracted text features.

### Random Forest

Random Forest combines multiple decision trees to improve classification performance and reduce overfitting.

### Multinomial Naive Bayes

Multinomial Naive Bayes is particularly suitable for text classification problems because it works effectively with word-frequency-based features such as TF-IDF.

---

## 10. Model Evaluation

The models are evaluated using four main metrics.

### Accuracy

Measures the percentage of correctly classified news articles.

### Precision

Measures how many articles predicted as a particular class were actually from that class.

### Recall

Measures how many articles belonging to a class were correctly identified.

### F1 Score

The F1 Score provides a balance between precision and recall.

The model comparison is based on these evaluation metrics, and the best-performing model is selected for final prediction.

---

## 11. Installation

Make sure Python is installed on your system.

Install the required libraries using:

```bash
pip install -r requirements.txt
```

---

## 12. Running the Project

Navigate to the `src` directory:

```bash
cd src
```

Train the models:

```bash
python train_model.py
```

After successful training, the following files will be created:

```text
fake_news_model.pkl
tfidf_vectorizer.pkl
```

Run the prediction system:

```bash
python predict.py
```

Enter a news article when prompted.

Example:

```text
Enter the news article: Scientists announced a new research project...
```

The system will display:

```text
Prediction: Real News
```

or:

```text
Prediction: Fake News
```

---

## 13. Example

Input:

```text
Scientists have announced a new research project to improve renewable energy technologies.
```

Output:

```text
Prediction: Real News
```

The actual prediction depends on the trained model and dataset.

---

## 14. Advantages

* Automatically detects potentially fake news.
* Reduces the need for manual classification.
* Uses NLP for processing textual information.
* Compares multiple Machine Learning algorithms.
* Provides measurable model performance.
* Saved model can be reused without retraining every time.
* Can be extended into a web or mobile application.

---

## 15. Limitations

* Prediction quality depends on the quality and size of the dataset.
* The model may not correctly identify completely new types of misinformation.
* News context and sarcasm can be difficult for traditional Machine Learning models.
* A prediction should not be treated as a replacement for professional fact-checking.
* Dataset bias can affect model performance.

---

## 16. Future Scope

The project can be further improved by:

* Using advanced NLP techniques.
* Implementing deep learning models such as LSTM or Transformer-based models.
* Adding a web interface using Flask or Streamlit.
* Creating an API for real-time predictions.
* Adding multilingual fake news detection.
* Integrating trusted fact-checking sources.
* Adding confidence scores to predictions.
* Deploying the system on a cloud platform.
* Developing a mobile application.

---

## 17. Conclusion

The Fake News Detection System demonstrates how Machine Learning and Natural Language Processing can be used to classify news articles as Fake News or Real News.

The project preprocesses textual data, converts news articles into numerical TF-IDF features, trains multiple Machine Learning algorithms, evaluates their performance, and selects the best-performing model.

The final trained model can be saved and reused to classify new news articles, making the project suitable as a foundation for a larger real-time Fake News Detection application.

---

## 18. Author

**Project:** Fake News Detection Using Machine Learning

**Technology:** Python, Machine Learning and Natural Language Processing
