# 🧬 Clinical Trial Disease Category Classification using NLP & Machine Learning

## 📌 Project Overview

The healthcare industry generates massive amounts of unstructured clinical trial data, including medical summaries, treatment details, eligibility criteria, and disease-related information.

This project focuses on building an intelligent **Natural Language Processing (NLP)** and **Machine Learning** system to automatically classify clinical trial summaries into appropriate disease categories.

The system uses:

* NLP preprocessing
* TF-IDF Vectorization
* Machine Learning classification
* KMeans Clustering
* Interactive Streamlit dashboard

to analyze and predict disease categories from clinical trial text data.

---

# 🎯 Objectives

The main objectives of this project are:

* Clean and preprocess clinical trial text data
* Perform Exploratory Data Analysis (EDA)
* Apply NLP techniques to medical summaries
* Convert text into numerical vectors using TF-IDF
* Perform KMeans clustering analysis
* Classify disease categories using Machine Learning
* Compare multiple ML algorithms
* Build an interactive Streamlit application
* Generate healthcare analytics insights

---

# 🏥 Problem Statement

Clinical trial datasets contain large volumes of unstructured medical text data that are difficult to analyze manually.

This project solves the problem by:

✔ Converting raw medical text into structured numerical features
✔ Identifying hidden disease-related patterns
✔ Automatically predicting disease categories
✔ Grouping similar clinical studies using clustering

---

# 🚀 Features

## ✅ NLP Features

* Text Cleaning
* Tokenization
* Stopword Removal
* Lemmatization
* TF-IDF Vectorization

---

## ✅ Machine Learning Features

* Logistic Regression
* Naive Bayes
* Support Vector Machine (SVM)

---

## ✅ Clustering Features

* KMeans Clustering
* Elbow Method
* Cluster Analysis
* Cluster Visualization

---

## ✅ Streamlit Dashboard Features

* Home Dashboard
* Dataset Overview
* EDA Dashboard
* Clustering Analysis
* Disease Prediction System
* Model Performance Dashboard
* About Project Page

---

# 🛠️ Technologies Used

| Technology   | Purpose                   |
| ------------ | ------------------------- |
| Python       | Core Programming          |
| Pandas       | Data Analysis             |
| NumPy        | Numerical Computation     |
| NLTK         | NLP Processing            |
| Scikit-learn | Machine Learning          |
| TF-IDF       | Feature Extraction        |
| KMeans       | Clustering                |
| Plotly       | Interactive Visualization |
| Seaborn      | Statistical Visualization |
| Matplotlib   | Data Visualization        |
| Streamlit    | Web Application           |

---

# 📂 Project Structure

```bash
clinical-trial-disease-classification/
│
├── Clinical_Trial_Disease_Classification.ipynb
├── app.py
├── requirements.txt
├── README.md
│
├── clinical_trials_raw_patient2trial_conditions.csv
├── cleaned_clinical_trials.csv
├── clustered_clinical_trials.csv
│
├── classifier.pkl
├── tfidf.pkl
├── encoder.pkl
├── kmeans.pkl
```

---

# ⚙️ Project Workflow

```text
Clinical Trial Dataset
            ↓
Data Cleaning & Preprocessing
            ↓
NLP Processing
            ↓
TF-IDF Vectorization
            ↓
KMeans Clustering
            ↓
Machine Learning Classification
            ↓
Disease Prediction
            ↓
Interactive Streamlit Dashboard
```

---

# 📊 Exploratory Data Analysis (EDA)

The EDA dashboard includes:

* Disease category distribution
* Word frequency analysis
* Word cloud visualization
* Summary length analysis
* Cluster distribution
* Correlation heatmaps
* Clinical insights

---

# 🧩 Clustering Analysis

KMeans clustering was used to group similar clinical trial summaries.

## Cluster Names

| Cluster   | Description                       |
| --------- | --------------------------------- |
| Cluster 0 | Cancer & Tumor Studies            |
| Cluster 1 | Cardiovascular & Diabetes Studies |
| Cluster 2 | Neurological & Other Disorders    |

---

# 🤖 Machine Learning Models

## 1. Logistic Regression

* Baseline NLP classifier
* Fast and interpretable

## 2. Naive Bayes

* Probability-based text classifier
* Efficient for NLP tasks

## 3. Support Vector Machine (SVM)

* Highest classification accuracy
* Best for high-dimensional TF-IDF data

## 4. KMeans Clustering

* Unsupervised learning algorithm
* Groups similar clinical studies

---

# 📈 Evaluation Metrics

The models were evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

---

# 🧠 NLP Techniques Used

* Text Normalization
* Tokenization
* Stopword Removal
* Lemmatization
* TF-IDF Vectorization

---

# 📌 Streamlit Application Pages

## 🏠 Home Page

Project introduction and overview dashboard.

## 📂 Dataset Overview

Dataset statistics and structure analysis.

## 📊 EDA Dashboard

Interactive visual analytics and healthcare insights.

## 🧩 Clustering Analysis

Cluster distribution and hidden pattern discovery.

## 🩺 Disease Prediction

Predict disease category from clinical trial summaries.

## 📈 Model Performance

Compare ML model performance metrics.

## ℹ️ About Project

Project explanation and workflow.

---

# ▶️ Installation & Execution

## Step 1: Clone Repository

```bash
git clone <repository-url>
```

---

## Step 2: Install Requirements

```bash
pip install -r requirements.txt
```

---

## Step 3: Run Jupyter Notebook

```bash
jupyter notebook
```

---

## Step 4: Run Streamlit Application

```bash
streamlit run app.py
```

---

# 📌 Sample Prediction Input

```text
This clinical trial evaluates chemotherapy treatment effectiveness in breast cancer patients with tumor progression.
```

---

# 📌 Sample Output

```text
Predicted Disease Category:
Breast Cancer

Predicted Cluster:
Cancer & Tumor Studies
```

---

# 💡 Key Insights

✔ NLP preprocessing improved medical text quality

✔ TF-IDF extracted important healthcare keywords

✔ SVM achieved the highest prediction accuracy

✔ KMeans clustering identified hidden research patterns

✔ Streamlit enabled interactive healthcare analytics

---

# 🔮 Future Enhancements

* Deep Learning Models
* BERT-based Medical NLP
* Real-Time API Deployment
* Multi-label Disease Classification
* Medical Recommendation System
* AI Medical Chatbot

---

# 📌 Conclusion

This project successfully combines:

* Healthcare Analytics
* Natural Language Processing
* Machine Learning
* Clustering Analysis
* Interactive Visualization

to build an intelligent Clinical Trial Disease Classification System.

The application helps automate disease classification, improve medical research organization, and support AI-driven healthcare analytics.

---

# 👨‍💻 Developed Using

```text
Python | NLP | Machine Learning | Streamlit
Healthcare Analytics | Clinical Trial Analysis
```
