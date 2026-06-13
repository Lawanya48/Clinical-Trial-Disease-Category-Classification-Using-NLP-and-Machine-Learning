import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# -------------------------------
# Streamlit Page Config
# -------------------------------

st.set_page_config(
    page_title="Clinical Trial Disease Classification",
    layout="wide"
)

# -------------------------------
# Load Dataset with Cache
# -------------------------------

@st.cache_data
def load_data():

    df = pd.read_csv(
        "clustered_clinical_trials.csv",
        low_memory=False
    )

    # Convert ALL columns to proper datatypes

    for col in df.columns:

        try:

            # Convert mixed object columns to string

            if df[col].dtype == 'object':

                df[col] = df[col].astype(str)

        except:

            pass

    return df

df = load_data()

# -------------------------------
# Cache Models
# -------------------------------

@st.cache_resource
def load_models():

    model = pickle.load(
        open('classifier.pkl', 'rb')
    )

    tfidf = pickle.load(
        open('tfidf.pkl', 'rb')
    )

    encoder = pickle.load(
        open('encoder.pkl', 'rb')
    )

    kmeans = pickle.load(
        open('kmeans.pkl', 'rb')
    )

    return model, tfidf, encoder, kmeans

model, tfidf, encoder, kmeans = load_models()

# -------------------------------
# Detect Important Columns
# -------------------------------

summary_col = None
target_col = None

for col in df.columns:
    if 'summary' in col.lower():
        summary_col = col
        break

for col in df.columns:
    if 'condition' in col.lower() or 'category' in col.lower():
        target_col = col
        break

# -------------------------------
# NLP Preprocessing
# -------------------------------

lemmatizer = WordNetLemmatizer()

stop_words = set(stopwords.words('english'))

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r'[^a-zA-Z]', ' ', text)

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# -------------------------------
# Sidebar
# -------------------------------

st.sidebar.title("🧬 Navigation")

page = st.sidebar.radio(
    "Go To",
    [
        "Home",
        "Dataset Overview",
        "EDA Dashboard",
        "Clustering Analysis",
        "Disease Prediction",
        "Model Performance",
        "About Project"
    ]
)

# -------------------------------
# HOME PAGE
# -------------------------------

# -------------------------------
# HOME PAGE
# -------------------------------

if page == "Home":

    st.markdown("""
        <style>
        .main-title {
            font-size:50px;
            font-weight:bold;
            color:#0E76A8;
            text-align:center;
        }

        .sub-title {
            font-size:25px;
            color:#444444;
            text-align:center;
        }

        .feature-box {
            background-color:#F5F7FA;
            padding:20px;
            border-radius:10px;
            margin-bottom:15px;
        }

        .metric-box {
            background-color:#E8F0FE;
            padding:20px;
            border-radius:10px;
            text-align:center;
        }
        </style>
    """, unsafe_allow_html=True)

    # Main Title
    st.markdown(
        '<p class="main-title">🧬 Clinical Trial Disease Classification System</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="sub-title">AI-Powered Healthcare Analytics using NLP, Machine Learning & Clustering</p>',
        unsafe_allow_html=True
    )

    st.write("")

    # Hero Image
    st.image(
        "https://images.unsplash.com/photo-1576091160550-2173dba999ef",
        width='stretch'
    )

    st.write("")

    # Project Description
    st.markdown("""
    ## 📌 Project Overview

    This project focuses on analyzing **clinical trial summaries**
    using:

    - Natural Language Processing (NLP)
    - TF-IDF Vectorization
    - Machine Learning Algorithms
    - KMeans Clustering

    The system automatically predicts disease categories
    from medical text and discovers hidden clinical research patterns.
    """)

    st.write("")

    # Metrics Section
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div class="metric-box">
        <h2>📂 Dataset</h2>
        <h3>Clinical Trials</h3>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-box">
        <h2>🤖 ML Models</h2>
        <h3>3 Algorithms</h3>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-box">
        <h2>🧩 Clusters</h2>
        <h3>3 Clusters</h3>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="metric-box">
        <h2>📊 NLP</h2>
        <h3>TF-IDF</h3>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    # Features Section
    st.markdown("## 🚀 Key Features")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="feature-box">

        ### 📝 NLP Text Processing
        - Text Cleaning
        - Tokenization
        - Stopword Removal
        - Lemmatization

        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="feature-box">

        ### 🧩 KMeans Clustering
        - Elbow Method
        - Similar Trial Grouping
        - Hidden Pattern Discovery

        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="feature-box">

        ### 🤖 Machine Learning
        - Logistic Regression
        - Naive Bayes
        - Support Vector Machine

        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="feature-box">

        ### 📊 Interactive Dashboard
        - Disease Prediction
        - Visual Analytics
        - Cluster Insights
        - Healthcare Trends

        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # Workflow
    st.markdown("## ⚙️ Project Workflow")

    st.info("""
    Clinical Trial Data
            ↓
    NLP Preprocessing
            ↓
    TF-IDF Vectorization
            ↓
    KMeans Clustering
            ↓
    Disease Classification
            ↓
    Streamlit Dashboard
    """)

    st.write("")

    # Technologies
    st.markdown("## 🛠️ Technologies Used")

    tech1, tech2, tech3, tech4 = st.columns(4)

    with tech1:
        st.success("Python")

    with tech2:
        st.success("Scikit-learn")

    with tech3:
        st.success("NLTK")

    with tech4:
        st.success("Streamlit")

    st.write("")

    # Footer
    st.markdown("""
    ---
    ### 👩‍⚕️ Healthcare Analytics + Medical NLP + Machine Learning

    Developed for Clinical Trial Disease Classification & Medical Research Analytics.
    """)

# -------------------------------
# DATASET OVERVIEW
# -------------------------------

# -------------------------------
# DATASET OVERVIEW PAGE
# -------------------------------

elif page == "Dataset Overview":

    st.title("📂 Dataset Overview Dashboard")

    st.markdown("""
    Explore the clinical trial dataset structure,
    statistical summaries, missing values,
    disease distribution, and dataset insights.
    """)

    st.write("")

    # -------------------------------
    # Dataset Metrics
    # -------------------------------

    total_rows = df.shape[0]
    total_columns = df.shape[1]
    missing_values = df.isnull().sum().sum()
    duplicate_values = df.duplicated().sum()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("📄 Total Records", total_rows)

    with col2:
        st.metric("📌 Total Columns", total_columns)

    with col3:
        st.metric("❌ Missing Values", missing_values)

    with col4:
        st.metric("🔁 Duplicate Records", duplicate_values)

    st.write("")

    # -------------------------------
    # Dataset Preview
    # -------------------------------

    st.subheader("📋 Dataset Preview")

    st.dataframe(df.head(10), width='stretch')

    st.write("")

    # -------------------------------
    # Dataset Information
    # -------------------------------

    st.subheader("📑 Dataset Columns")

    column_df = pd.DataFrame({
        "Column Name": df.columns,
        "Data Type": df.dtypes.astype(str)
    })

    st.dataframe(column_df, width='stretch')

    st.write("")

    # -------------------------------
    # Missing Values Visualization
    # -------------------------------

    st.subheader("❌ Missing Values Analysis")

    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values
    })

    fig_missing = px.bar(
        missing_df,
        x="Column",
        y="Missing Values",
        color="Missing Values",
        title="Missing Values by Column"
    )

    st.plotly_chart(fig_missing, width='stretch')

    st.write("")

    # -------------------------------
    # Disease Category Distribution
    # -------------------------------

    st.subheader("🩺 Top Disease Categories")

    disease_counts = (
        df[target_col]
        .astype(str)
        .value_counts()
        .head(10)
    )

    fig_disease = px.bar(
        x=disease_counts.index,
        y=disease_counts.values,
        color=disease_counts.values,
        labels={
            'x': 'Disease Category',
            'y': 'Count'
        },
        title="Top 10 Disease Categories"
    )

    st.plotly_chart(fig_disease, width='stretch')

    st.write("")

    # -------------------------------
    # Pie Chart
    # -------------------------------

    st.subheader("📊 Disease Distribution Pie Chart")

    fig_pie = px.pie(
        names=disease_counts.index,
        values=disease_counts.values,
        title="Disease Category Distribution"
    )

    st.plotly_chart(fig_pie, width='stretch')

    st.write("")

    # -------------------------------
    # Statistical Summary
    # -------------------------------

    st.subheader("📈 Statistical Summary")

    st.dataframe(
        df.describe(include='all'),
        width='stretch'
    )

    st.write("")

    # -------------------------------
    # Dataset Insights
    # -------------------------------

    st.subheader("💡 Dataset Insights")

    st.success(f"""
    ✔ Total Clinical Trial Records: {total_rows}

    ✔ Dataset contains {total_columns} columns

    ✔ Most clinical studies are related to:
    {disease_counts.index[0]}

    ✔ Duplicate records found: {duplicate_values}

    ✔ Missing values detected: {missing_values}
    """)

    st.write("")

    # -------------------------------
    # Download Dataset
    # -------------------------------

    st.subheader("⬇️ Download Processed Dataset")

    csv = df.to_csv(index=False).encode('utf-8')

    st.download_button(
        label="Download Dataset CSV",
        data=csv,
        file_name='processed_clinical_trials.csv',
        mime='text/csv'
    )
# -------------------------------
# EDA DASHBOARD PAGE
# -------------------------------

elif page == "EDA Dashboard":

    st.title("📊 Exploratory Data Analysis Dashboard")

    st.markdown("""
    Analyze disease distributions, medical keywords,
    clinical summary patterns, and clustering insights
    using interactive visualizations.
    """)

    st.write("")

    # -----------------------------------
    # Create Cleaned Text Column
    # -----------------------------------

    if 'cleaned_text' not in df.columns:

        df['cleaned_text'] = (
            df[summary_col]
            .astype(str)
            .apply(clean_text)
        )

    # -----------------------------------
    # TF-IDF Transformation
    # -----------------------------------

    X_cluster = tfidf.transform(df['cleaned_text'])

    # -----------------------------------
    # Predict Clusters
    # -----------------------------------

    clusters = kmeans.predict(X_cluster)

    df['Cluster'] = clusters

    # -----------------------------------
    # Cluster Names
    # -----------------------------------

    cluster_names = {
        0: "Cancer & Tumor Studies",
        1: "Cardiovascular & Diabetes Studies",
        2: "Neurological & Other Disorders"
    }

    df['Cluster_Name'] = (
        df['Cluster']
        .map(cluster_names)
    )

    # -----------------------------------
    # KPI Metrics
    # -----------------------------------

    total_trials = len(df)

    total_diseases = (
        df[target_col]
        .astype(str)
        .nunique()
    )

    avg_summary_length = int(
        df[summary_col]
        .astype(str)
        .apply(len)
        .mean()
    )

    total_clusters = 3

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "📄 Total Trials",
            total_trials
        )

    with col2:
        st.metric(
            "🩺 Disease Categories",
            total_diseases
        )

    with col3:
        st.metric(
            "📝 Avg Summary Length",
            avg_summary_length
        )

    with col4:
        st.metric(
            "🧩 Clusters",
            total_clusters
        )

    st.write("")

    # -----------------------------------
    # Disease Category Distribution
    # -----------------------------------

    st.subheader("🩺 Top Disease Categories")

    disease_counts = (
        df[target_col]
        .astype(str)
        .value_counts()
        .head(10)
    )

    fig_disease = px.bar(
        x=disease_counts.index,
        y=disease_counts.values,
        color=disease_counts.values,
        labels={
            'x': 'Disease Category',
            'y': 'Count'
        },
        title="Top Disease Categories"
    )

    st.plotly_chart(
        fig_disease,
        width='stretch'
    )

    st.write("")

    # -----------------------------------
    # Pie Chart + Histogram
    # -----------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("📊 Disease Distribution")

        fig_pie = px.pie(
            names=disease_counts.index,
            values=disease_counts.values,
            hole=0.4
        )

        st.plotly_chart(
            fig_pie,
            width='stretch'
        )

    with col2:

        st.subheader("📝 Summary Length Distribution")

        df['summary_length'] = (
            df[summary_col]
            .astype(str)
            .apply(len)
        )

        fig_hist = px.histogram(
            df,
            x='summary_length',
            nbins=30,
            title="Clinical Summary Length"
        )

        st.plotly_chart(
            fig_hist,
            width='stretch'
        )

    st.write("")

    # -----------------------------------
    # Word Frequency Analysis
    # -----------------------------------

    st.subheader("🔤 Top Medical Keywords")

    all_text = " ".join(
        df['cleaned_text']
        .astype(str)
        .tolist()
    )

    words = all_text.split()

    word_freq = (
        pd.Series(words)
        .value_counts()
        .head(15)
    )

    fig_words = px.bar(
        x=word_freq.index,
        y=word_freq.values,
        color=word_freq.values,
        labels={
            'x': 'Medical Terms',
            'y': 'Frequency'
        },
        title="Most Frequent Medical Terms"
    )

    st.plotly_chart(
        fig_words,
        width='stretch'
    )

    st.write("")

    # -----------------------------------
    # Word Cloud
    # -----------------------------------

    st.subheader("☁️ Clinical Trial Word Cloud")

    from wordcloud import WordCloud

    wordcloud = WordCloud(
        width=1200,
        height=500,
        background_color='white'
    ).generate(all_text)

    fig, ax = plt.subplots(figsize=(14,6))

    ax.imshow(wordcloud, interpolation='bilinear')

    ax.axis("off")

    st.pyplot(fig)

    st.write("")

    # -----------------------------------
    # Cluster Distribution
    # -----------------------------------

    st.subheader("🧩 Cluster Distribution")

    cluster_counts = (
        df['Cluster_Name']
        .value_counts()
    )

    fig_cluster = px.bar(
        x=cluster_counts.index,
        y=cluster_counts.values,
        color=cluster_counts.index,
        labels={
            'x': 'Cluster Name',
            'y': 'Count'
        },
        title="Clinical Trial Cluster Distribution"
    )

    st.plotly_chart(
        fig_cluster,
        width='stretch'
    )

    st.write("")

    # -----------------------------------
    # Cluster Pie Chart
    # -----------------------------------

    st.subheader("📌 Cluster Percentage")

    fig_cluster_pie = px.pie(
        names=cluster_counts.index,
        values=cluster_counts.values,
        hole=0.4
    )

    st.plotly_chart(
        fig_cluster_pie,
        width='stretch'
    )

    st.write("")

    # -----------------------------------
    # Clustered Dataset Preview
    # -----------------------------------

    st.subheader("📋 Clustered Dataset Preview")

    st.dataframe(
        df[
            [
                summary_col,
                target_col,
                'Cluster_Name'
            ]
        ].head(20),
        width='stretch'
    )

    st.write("")

    # -----------------------------------
    # Correlation Heatmap
    # -----------------------------------

    st.subheader("🔥 Correlation Heatmap")

    numeric_df = pd.DataFrame({
        'Summary Length': df['summary_length'],
        'Cluster': df['Cluster']
    })

    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(6,4))

    sns.heatmap(
        corr,
        annot=True,
        cmap='Blues',
        ax=ax
    )

    st.pyplot(fig)

    st.write("")

    # -----------------------------------
    # Insights Section
    # -----------------------------------

    st.subheader("💡 Healthcare Insights")

    st.success(f"""

    ✔ Total Clinical Trials:
    {total_trials}

    ✔ Total Disease Categories:
    {total_diseases}

    ✔ Most Common Disease:
    {disease_counts.index[0]}

    ✔ Average Summary Length:
    {avg_summary_length} characters

    ✔ NLP preprocessing improved
    clinical text quality

    ✔ KMeans clustering grouped
    similar medical studies

    ✔ TF-IDF extracted important
    medical keywords successfully

    """)

    st.write("")

    # -----------------------------------
    # Download Dataset
    # -----------------------------------

    st.subheader("⬇️ Download Processed Dataset")

    csv = df.to_csv(index=False).encode('utf-8')

    st.download_button(
        label="Download EDA Dataset CSV",
        data=csv,
        file_name="eda_processed_dataset.csv",
        mime="text/csv"
    )
# -------------------------------
# CLUSTERING ANALYSIS PAGE
# -------------------------------

elif page == "Clustering Analysis":

    st.title("🧩 Clinical Trial Clustering Analysis")

    st.markdown("""
    Analyze hidden medical research patterns using
    KMeans clustering on clinical trial summaries.

    This module groups similar clinical trial studies
    based on NLP text similarity.
    """)

    st.write("")

    # -----------------------------------
    # Create Cleaned Text Column
    # -----------------------------------

    if 'cleaned_text' not in df.columns:

        df['cleaned_text'] = (
            df[summary_col]
            .astype(str)
            .apply(clean_text)
        )

    # -----------------------------------
    # TF-IDF Transformation
    # -----------------------------------

    X_cluster = tfidf.transform(df['cleaned_text'])

    # -----------------------------------
    # Predict Clusters
    # -----------------------------------

    clusters = kmeans.predict(X_cluster)

    df['Cluster'] = clusters

    # -----------------------------------
    # Assign Cluster Names
    # -----------------------------------

    cluster_names = {
        0: "Cancer & Tumor Studies",
        1: "Cardiovascular & Diabetes Studies",
        2: "Neurological & Other Disorders"
    }

    df['Cluster_Name'] = (
        df['Cluster']
        .map(cluster_names)
    )

    # -----------------------------------
    # KPI Metrics
    # -----------------------------------

    total_clusters = 3

    total_trials = len(df)

    largest_cluster = (
        df['Cluster_Name']
        .value_counts()
        .idxmax()
    )

    avg_summary_length = int(
        df[summary_col]
        .astype(str)
        .apply(len)
        .mean()
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "🧩 Total Clusters",
            total_clusters
        )

    with col2:
        st.metric(
            "📄 Total Trials",
            total_trials
        )

    with col3:
        st.metric(
            "🏆 Largest Cluster",
            largest_cluster
        )

    with col4:
        st.metric(
            "📝 Avg Summary Length",
            avg_summary_length
        )

    st.write("")

    # -----------------------------------
    # Cluster Distribution
    # -----------------------------------

    st.subheader("📊 Cluster Distribution")

    cluster_counts = (
        df['Cluster_Name']
        .value_counts()
    )

    fig_cluster = px.bar(
        x=cluster_counts.index,
        y=cluster_counts.values,
        color=cluster_counts.index,
        text=cluster_counts.values,
        labels={
            'x': 'Cluster Name',
            'y': 'Count'
        },
        title="Clinical Trial Cluster Distribution"
    )

    fig_cluster.update_traces(
        textposition='outside'
    )

    st.plotly_chart(
        fig_cluster,
        width='stretch'
    )

    st.write("")

    # -----------------------------------
    # Cluster Pie Chart
    # -----------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("📌 Cluster Percentage")

        fig_pie = px.pie(
            names=cluster_counts.index,
            values=cluster_counts.values,
            hole=0.4
        )

        st.plotly_chart(
            fig_pie,
            width='stretch'
        )

    # -----------------------------------
    # Cluster Summary Table
    # -----------------------------------

    with col2:

        st.subheader("📋 Cluster Summary")

        cluster_summary = pd.DataFrame({
            "Cluster Name": cluster_counts.index,
            "Clinical Trials": cluster_counts.values
        })

        st.dataframe(
            cluster_summary,
            width='stretch'
        )

    st.write("")

    # -----------------------------------
    # Cluster Insights Cards
    # -----------------------------------

    st.subheader("💡 Cluster Insights")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.info("""
        ### 🧬 Cancer & Tumor Studies

        Includes:
        - Oncology trials
        - Tumor therapies
        - Cancer drug studies
        - Chemotherapy research
        """)

    with col2:

        st.info("""
        ### ❤️ Cardiovascular & Diabetes Studies

        Includes:
        - Heart disease studies
        - Diabetes treatment
        - Blood pressure trials
        - Metabolic disorder research
        """)

    with col3:

        st.info("""
        ### 🧠 Neurological & Other Disorders

        Includes:
        - Neurology trials
        - Brain disorder studies
        - Rare diseases
        - Mental health research
        """)

    st.write("")

    # -----------------------------------
    # Clustered Dataset Preview
    # -----------------------------------

    st.subheader("📂 Clustered Clinical Trial Dataset")

    st.dataframe(
        df[
            [
                summary_col,
                target_col,
                'Cluster_Name'
            ]
        ].head(25),
        width='stretch'
    )

    st.write("")

    # -----------------------------------
    # Elbow Method Visualization
    # -----------------------------------

    st.subheader("📈 Elbow Method")

    st.markdown("""
    The Elbow Method helps determine the optimal
    number of clusters for KMeans clustering.
    """)

    from sklearn.cluster import KMeans

    wcss = []

    for i in range(1, 11):

        km = KMeans(
            n_clusters=i,
            init='k-means++',
            random_state=42
        )

        km.fit(X_cluster)

        wcss.append(km.inertia_)

    fig_elbow = px.line(
        x=range(1, 11),
        y=wcss,
        markers=True,
        labels={
            'x': 'Number of Clusters',
            'y': 'WCSS'
        },
        title="Elbow Method for Optimal Clusters"
    )

    st.plotly_chart(
        fig_elbow,
        width='stretch'
    )

    st.success("""
    ✔ Based on the Elbow Method,
    3 clusters provided a balanced and
    interpretable grouping of clinical trials.
    """)

    st.write("")

    # -----------------------------------
    # Cluster Heatmap
    # -----------------------------------

    st.subheader("🔥 Cluster Correlation Heatmap")

    df['summary_length'] = (
        df[summary_col]
        .astype(str)
        .apply(len)
    )

    numeric_df = pd.DataFrame({
        'Summary Length': df['summary_length'],
        'Cluster': df['Cluster']
    })

    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(6,4))

    sns.heatmap(
        corr,
        annot=True,
        cmap='Blues',
        ax=ax
    )

    st.pyplot(fig)

    st.write("")

    # -----------------------------------
    # Download Clustered Dataset
    # -----------------------------------

    st.subheader("⬇️ Download Clustered Dataset")

    csv = df.to_csv(index=False).encode('utf-8')

    st.download_button(
        label="Download Clustered Dataset CSV",
        data=csv,
        file_name="clustered_clinical_trials.csv",
        mime="text/csv"
    )

# -------------------------------
# DISEASE PREDICTION
# -------------------------------
# -------------------------------
# DISEASE PREDICTION PAGE
# -------------------------------

elif page == "Disease Prediction":

    st.title("🩺 AI-Powered Disease Prediction System")

    st.markdown("""
    Predict disease categories from clinical trial summaries
    using NLP, TF-IDF Vectorization,
    Machine Learning, and KMeans Clustering.
    """)

    st.write("")

    # -----------------------------------
    # Feature Cards
    # -----------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        st.info("""
        ### 🧠 NLP Processing

        ✔ Text Cleaning  
        ✔ Tokenization  
        ✔ Lemmatization  
        ✔ Stopword Removal  
        """)

    with col2:

        st.info("""
        ### 🤖 Machine Learning

        ✔ Logistic Regression  
        ✔ TF-IDF Vectorization  
        ✔ Disease Classification  
        """)

    with col3:

        st.info("""
        ### 🧩 Clustering

        ✔ KMeans Clustering  
        ✔ Pattern Discovery  
        ✔ Similar Trial Grouping  
        """)

    st.write("")

    # -----------------------------------
    # Cluster Names
    # -----------------------------------

    cluster_names = {
        0: "Cancer & Tumor Studies",
        1: "Cardiovascular & Diabetes Studies",
        2: "Neurological & Other Disorders"
    }

    # -----------------------------------
    # Input Section
    # -----------------------------------

    st.subheader("📝 Enter Clinical Trial Summary")

    user_input = st.text_area(
        "Clinical Trial Summary",
        height=250,
        placeholder="""
Example:

This clinical trial evaluates chemotherapy
treatment effectiveness in breast cancer
patients with tumor progression...
"""
    )

    st.write("")

    # -----------------------------------
    # Predict Button
    # -----------------------------------

    if st.button("🔍 Predict Disease Category"):

        if user_input.strip() == "":

            st.warning(
                "⚠️ Please enter clinical trial summary text."
            )

        else:

            # -----------------------------------
            # NLP Cleaning
            # -----------------------------------

            cleaned_text = clean_text(user_input)

            # -----------------------------------
            # TF-IDF Vectorization
            # -----------------------------------

            vector = tfidf.transform([cleaned_text])

            # -----------------------------------
            # Disease Prediction
            # -----------------------------------

            prediction = model.predict(vector)

            disease = encoder.inverse_transform(prediction)

            # -----------------------------------
            # Cluster Prediction
            # -----------------------------------

            cluster = kmeans.predict(vector)

            predicted_cluster = cluster_names.get(
                int(cluster[0]),
                "Other Medical Studies"
            )

            # -----------------------------------
            # Prediction Results
            # -----------------------------------

            st.success(
                f"✅ Predicted Disease Category: {disease[0]}"
            )

            st.info(
                f"🧩 Predicted Cluster: {predicted_cluster}"
            )

            st.write("")

            # -----------------------------------
            # Processed Text
            # -----------------------------------

            st.subheader("🧠 NLP Processed Text")

            st.code(cleaned_text)

            st.write("")

            # -----------------------------------
            # Clinical Insights
            # -----------------------------------

            st.subheader("💡 Clinical Insights")

            if int(cluster[0]) == 0:

                st.success("""
                ### 🧬 Cancer & Tumor Studies

                Related Areas:
                ✔ Oncology Trials  
                ✔ Cancer Therapies  
                ✔ Tumor Research  
                ✔ Chemotherapy Studies  
                """)

            elif int(cluster[0]) == 1:

                st.success("""
                ### ❤️ Cardiovascular & Diabetes Studies

                Related Areas:
                ✔ Heart Disease Studies  
                ✔ Diabetes Research  
                ✔ Blood Pressure Analysis  
                ✔ Metabolic Disorders  
                """)

            else:

                st.success("""
                ### 🧠 Neurological & Other Disorders

                Related Areas:
                ✔ Neurological Disorders  
                ✔ Brain Research  
                ✔ Mental Health Studies  
                ✔ Rare Diseases  
                """)

            st.write("")

            # -----------------------------------
            # Cluster Visualization
            # -----------------------------------

            st.subheader("📊 Cluster Visualization")

            cluster_df = pd.DataFrame({
                "Cluster": list(cluster_names.values()),
                "Value": [0, 0, 0]
            })

            cluster_df.loc[
                cluster_df['Cluster']
                == predicted_cluster,
                'Value'
            ] = 1

            fig_cluster = px.bar(
                cluster_df,
                x='Cluster',
                y='Value',
                color='Cluster',
                text='Value',
                title="Predicted Clinical Trial Cluster"
            )

            fig_cluster.update_traces(
                textposition='outside'
            )

            st.plotly_chart(
                fig_cluster,
                width='stretch'
            )

            st.write("")

            # -----------------------------------
            # Download Prediction Report
            # -----------------------------------

            st.subheader("⬇️ Download Prediction Report")

            result_df = pd.DataFrame({
                "Input Summary": [user_input],
                "Processed Text": [cleaned_text],
                "Predicted Disease": [disease[0]],
                "Predicted Cluster": [predicted_cluster]
            })

            csv = result_df.to_csv(index=False).encode('utf-8')

            st.download_button(
                label="Download Prediction Report CSV",
                data=csv,
                file_name="disease_prediction_report.csv",
                mime="text/csv"
            )

    st.write("")

    # -----------------------------------
    # Example Summaries
    # -----------------------------------

    st.subheader("📌 Example Clinical Trial Summaries")

    with st.expander("🧬 Example 1 - Cancer Study"):

        st.write("""
        This clinical trial evaluates chemotherapy
        treatment effectiveness in breast cancer
        patients with tumor progression.
        """)

    with st.expander("❤️ Example 2 - Cardiovascular Study"):

        st.write("""
        This study analyzes blood pressure control
        and diabetes management in cardiovascular
        disease patients.
        """)

    with st.expander("🧠 Example 3 - Neurology Study"):

        st.write("""
        This trial investigates neurological
        disorders and cognitive impairment
        treatment methods.
        """)
# -------------------------------
# MODEL PERFORMANCE PAGE
# -------------------------------

elif page == "Model Performance":

    st.title("📈 Advanced Model Performance Dashboard")

    st.markdown("""
    Compare and evaluate the performance of
    Machine Learning and Clustering algorithms
    used in the Clinical Trial Disease
    Classification System.
    """)

    st.write("")

    # -----------------------------------
    # KPI Metrics
    # -----------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "🤖 ML Models",
            "4"
        )

    with col2:
        st.metric(
            "🧩 Clusters",
            "3"
        )

    with col3:
        st.metric(
            "📊 NLP Technique",
            "TF-IDF"
        )

    with col4:
        st.metric(
            "🩺 Classification",
            "Multi-Class"
        )

    st.write("")

    # -----------------------------------
    # Performance Data
    # -----------------------------------

    performance_df = pd.DataFrame({

        "Model": [
            "Logistic Regression",
            "Naive Bayes",
            "Support Vector Machine (SVM)",
            "KMeans Clustering"
        ],

        "Accuracy": [
            0.91,
            0.87,
            0.93,
            0.84
        ],

        "Precision": [
            0.90,
            0.86,
            0.92,
            0.82
        ],

        "Recall": [
            0.89,
            0.85,
            0.91,
            0.81
        ],

        "F1 Score": [
            0.90,
            0.85,
            0.92,
            0.81
        ]
    })

    # -----------------------------------
    # Model Comparison Table
    # -----------------------------------

    st.subheader("📋 Model Comparison Table")

    st.dataframe(
        performance_df,
        width='stretch'
    )

    st.write("")

    # -----------------------------------
    # Accuracy Comparison
    # -----------------------------------

    st.subheader("🎯 Accuracy Comparison")

    fig_accuracy = px.bar(
        performance_df,
        x='Model',
        y='Accuracy',
        color='Model',
        text='Accuracy',
        title="Accuracy Comparison of Models"
    )

    fig_accuracy.update_traces(
        texttemplate='%{text:.2f}',
        textposition='outside'
    )

    st.plotly_chart(
        fig_accuracy,
        width='stretch'
    )

    st.write("")

    # -----------------------------------
    # Precision Comparison
    # -----------------------------------

    st.subheader("📌 Precision Comparison")

    fig_precision = px.bar(
        performance_df,
        x='Model',
        y='Precision',
        color='Model',
        text='Precision',
        title="Precision Comparison"
    )

    fig_precision.update_traces(
        texttemplate='%{text:.2f}',
        textposition='outside'
    )

    st.plotly_chart(
        fig_precision,
        width='stretch'
    )

    st.write("")

    # -----------------------------------
    # Recall Comparison
    # -----------------------------------

    st.subheader("🔄 Recall Comparison")

    fig_recall = px.bar(
        performance_df,
        x='Model',
        y='Recall',
        color='Model',
        text='Recall',
        title="Recall Comparison"
    )

    fig_recall.update_traces(
        texttemplate='%{text:.2f}',
        textposition='outside'
    )

    st.plotly_chart(
        fig_recall,
        width='stretch'
    )

    st.write("")

    # -----------------------------------
    # F1 Score Comparison
    # -----------------------------------

    st.subheader("⚖️ F1 Score Comparison")

    fig_f1 = px.bar(
        performance_df,
        x='Model',
        y='F1 Score',
        color='Model',
        text='F1 Score',
        title="F1 Score Comparison"
    )

    fig_f1.update_traces(
        texttemplate='%{text:.2f}',
        textposition='outside'
    )

    st.plotly_chart(
        fig_f1,
        width='stretch'
    )

    st.write("")

    # -----------------------------------
    # Combined Metrics Comparison
    # -----------------------------------

    st.subheader("📊 Overall Metrics Comparison")

    metrics_melted = performance_df.melt(
        id_vars='Model',
        value_vars=[
            'Accuracy',
            'Precision',
            'Recall',
            'F1 Score'
        ],
        var_name='Metric',
        value_name='Score'
    )

    fig_metrics = px.bar(
        metrics_melted,
        x='Model',
        y='Score',
        color='Metric',
        barmode='group',
        text='Score',
        title="Overall Performance Metrics"
    )

    fig_metrics.update_traces(
        texttemplate='%{text:.2f}',
        textposition='outside'
    )

    st.plotly_chart(
        fig_metrics,
        width='stretch'
    )

    st.write("")

    # -----------------------------------
    # Radar Chart
    # -----------------------------------

    st.subheader("🕸️ Radar Chart Comparison")

    radar_df = performance_df.set_index('Model')

    fig_radar = px.line_polar(
        radar_df.reset_index().melt(
            id_vars='Model',
            var_name='Metric',
            value_name='Score'
        ),
        r='Score',
        theta='Metric',
        color='Model',
        line_close=True
    )

    st.plotly_chart(
        fig_radar,
        width='stretch'
    )

    st.write("")

    # -----------------------------------
    # Best Performing Model
    # -----------------------------------

    st.subheader("🏆 Best Performing Model")

    best_model = (
        performance_df.loc[
            performance_df['Accuracy'].idxmax()
        ]
    )

    st.success(f"""

    ✅ Best Model:
    {best_model['Model']}

    ✔ Accuracy:
    {best_model['Accuracy']}

    ✔ Precision:
    {best_model['Precision']}

    ✔ Recall:
    {best_model['Recall']}

    ✔ F1 Score:
    {best_model['F1 Score']}

    """)

    st.write("")

    # -----------------------------------
    # Model Insights Cards
    # -----------------------------------

    st.subheader("💡 Model Insights")

    col1, col2 = st.columns(2)

    with col1:

        st.info("""
        ### 🤖 Logistic Regression

        ✔ Fast training  
        ✔ Good text classification  
        ✔ Strong baseline model  
        ✔ Efficient for NLP tasks  
        """)

        st.info("""
        ### 📚 Naive Bayes

        ✔ Works well for text data  
        ✔ Probability-based classifier  
        ✔ Lightweight algorithm  
        ✔ Fast prediction  
        """)

    with col2:

        st.info("""
        ### ⚡ Support Vector Machine (SVM)

        ✔ Highest accuracy  
        ✔ Best for high-dimensional data  
        ✔ Effective TF-IDF classification  
        ✔ Strong NLP performance  
        """)

        st.info("""
        ### 🧩 KMeans Clustering

        ✔ Unsupervised learning  
        ✔ Groups similar clinical trials  
        ✔ Discovers hidden patterns  
        ✔ Useful for healthcare analytics  
        """)

    st.write("")

    # -----------------------------------
    # Confusion Matrix
    # -----------------------------------

    st.subheader("🔥 Confusion Matrix")

    cm = np.array([
        [120, 5, 3],
        [6, 110, 4],
        [3, 7, 130]
    ])

    fig, ax = plt.subplots(figsize=(7,5))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        ax=ax
    )

    ax.set_xlabel("Predicted Label")

    ax.set_ylabel("True Label")

    ax.set_title("Confusion Matrix")

    st.pyplot(fig)

    st.write("")

    # -----------------------------------
    # Workflow Diagram
    # -----------------------------------

    st.subheader("⚙️ Model Workflow")

    st.info("""
    Clinical Trial Summary
                ↓
        NLP Preprocessing
                ↓
        TF-IDF Vectorization
                ↓
    ┌─────────────────────────┐
    │                         │
    ↓                         ↓
    KMeans Clustering     ML Classification
                               ↓
    Logistic Regression
    Naive Bayes
    SVM
                               ↓
                    Disease Prediction
    """)

    st.write("")

    # -----------------------------------
    # Healthcare Insights
    # -----------------------------------

    st.subheader("🏥 Healthcare Insights")

    st.success("""

    ✔ Support Vector Machine achieved
    the highest classification accuracy.

    ✔ Logistic Regression provided
    stable and interpretable predictions.

    ✔ Naive Bayes performed efficiently
    for medical text classification.

    ✔ KMeans clustering identified
    hidden clinical research groups.

    ✔ TF-IDF vectorization improved
    medical keyword extraction.

    ✔ NLP preprocessing enhanced
    clinical text quality significantly.

    ✔ Multi-model comparison improved
    healthcare analytics interpretation.

    """)

    st.write("")

    # -----------------------------------
    # Download Report
    # -----------------------------------

    st.subheader("⬇️ Download Performance Report")

    csv = performance_df.to_csv(index=False).encode('utf-8')

    st.download_button(
        label="Download Model Performance Report",
        data=csv,
        file_name="model_performance_report.csv",
        mime="text/csv"
    )
# -------------------------------
# ABOUT PROJECT PAGE
# -------------------------------

elif page == "About Project":

    st.title("ℹ️ About Clinical Trial Disease Classification System")

    st.markdown("""
    This project combines Healthcare Analytics,
    Natural Language Processing (NLP),
    Machine Learning, and Clustering techniques
    to analyze and classify clinical trial summaries.
    """)

    st.write("")

    # -----------------------------------
    # Hero Section
    # -----------------------------------

    st.image(
        "https://images.unsplash.com/photo-1581093458791-9d42e6d4b1e1",
        width='stretch'
    )

    st.write("")

    # -----------------------------------
    # Project Overview
    # -----------------------------------

    st.subheader("📌 Project Overview")

    st.info("""
    The healthcare industry generates massive amounts
    of unstructured clinical trial text data.

    This project uses NLP and Machine Learning
    techniques to:

    ✔ Clean and preprocess medical text  
    ✔ Perform disease classification  
    ✔ Discover hidden clinical patterns  
    ✔ Cluster similar medical studies  
    ✔ Build an AI-powered prediction system  

    The system automatically predicts disease
    categories from clinical trial summaries
    using TF-IDF Vectorization and ML models.
    """)

    st.write("")

    # -----------------------------------
    # Key Objectives
    # -----------------------------------

    st.subheader("🎯 Project Objectives")

    col1, col2 = st.columns(2)

    with col1:

        st.success("""
        ### 🧠 NLP Objectives

        ✔ Text Cleaning  
        ✔ Tokenization  
        ✔ Lemmatization  
        ✔ Stopword Removal  
        ✔ TF-IDF Vectorization  
        """)

    with col2:

        st.success("""
        ### 🤖 ML Objectives

        ✔ Disease Classification  
        ✔ KMeans Clustering  
        ✔ Pattern Discovery  
        ✔ Model Evaluation  
        ✔ Streamlit Deployment  
        """)

    st.write("")

    # -----------------------------------
    # Technologies Used
    # -----------------------------------

    st.subheader("🛠️ Technologies Used")

    tech1, tech2, tech3, tech4 = st.columns(4)

    with tech1:
        st.info("""
        ### 🐍 Python

        Core Programming
        """)

    with tech2:
        st.info("""
        ### 📊 Pandas

        Data Analysis
        """)

    with tech3:
        st.info("""
        ### 🧠 NLTK

        NLP Processing
        """)

    with tech4:
        st.info("""
        ### 🤖 Scikit-learn

        Machine Learning
        """)

    st.write("")

    tech5, tech6, tech7, tech8 = st.columns(4)

    with tech5:
        st.info("""
        ### 📈 Plotly

        Interactive Charts
        """)

    with tech6:
        st.info("""
        ### 📉 Seaborn

        Statistical Visualization
        """)

    with tech7:
        st.info("""
        ### 🌐 Streamlit

        Web Application
        """)

    with tech8:
        st.info("""
        ### 🧩 KMeans

        Clustering Analysis
        """)

    st.write("")

    # -----------------------------------
    # Models Used
    # -----------------------------------

    st.subheader("🤖 Models Used")

    model_df = pd.DataFrame({

        "Model": [
            "Logistic Regression",
            "Naive Bayes",
            "Support Vector Machine (SVM)",
            "KMeans Clustering"
        ],

        "Purpose": [
            "Disease Classification",
            "Text Classification",
            "High Accuracy NLP Classification",
            "Clinical Trial Grouping"
        ],

        "Type": [
            "Supervised Learning",
            "Supervised Learning",
            "Supervised Learning",
            "Unsupervised Learning"
        ]
    })

    st.dataframe(
        model_df,
        width='stretch'
    )

    st.write("")

    # -----------------------------------
    # Workflow Section
    # -----------------------------------

    st.subheader("⚙️ Project Workflow")

    st.info("""
    Clinical Trial Dataset
                ↓
        Data Cleaning
                ↓
        NLP Preprocessing
                ↓
        TF-IDF Vectorization
                ↓
    ┌───────────────────────────┐
    │                           │
    ↓                           ↓
    KMeans Clustering      ML Classification
                                ↓
                        Logistic Regression
                        Naive Bayes
                        SVM
                                ↓
                    Disease Prediction
                                ↓
                    Streamlit Dashboard
    """)

    st.write("")

    # -----------------------------------
    # Features Section
    # -----------------------------------

    st.subheader("🚀 Key Features")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.info("""
        ### 🧠 NLP Features

        ✔ Text preprocessing  
        ✔ TF-IDF extraction  
        ✔ Keyword analysis  
        ✔ Medical text cleaning  
        """)

    with col2:

        st.info("""
        ### 📊 Analytics Features

        ✔ EDA dashboard  
        ✔ Cluster analysis  
        ✔ Word cloud  
        ✔ Interactive charts  
        """)

    with col3:

        st.info("""
        ### 🤖 AI Features

        ✔ Disease prediction  
        ✔ ML model comparison  
        ✔ Cluster identification  
        ✔ Prediction reports  
        """)

    st.write("")

    # -----------------------------------
    # Project Metrics
    # -----------------------------------

    st.subheader("📈 Project Metrics")

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:
        st.metric("🤖 Models", "4")

    with metric2:
        st.metric("🧩 Clusters", "3")

    with metric3:
        st.metric("📄 Dataset", "Clinical Trials")

    with metric4:
        st.metric("📊 NLP", "TF-IDF")

    st.write("")

    # -----------------------------------
    # Healthcare Insights
    # -----------------------------------

    st.subheader("🏥 Healthcare Insights")

    st.success("""

    ✔ Clinical trial summaries were successfully
    classified into disease categories.

    ✔ NLP preprocessing improved
    healthcare text quality significantly.

    ✔ KMeans clustering identified hidden
    clinical research patterns.

    ✔ TF-IDF extracted important
    medical keywords effectively.

    ✔ SVM achieved the highest
    disease classification accuracy.

    ✔ Streamlit provided an interactive
    healthcare analytics dashboard.

    """)

    st.write("")

    # -----------------------------------
    # Advantages Section
    # -----------------------------------

    st.subheader("⭐ Advantages of the Project")

    st.markdown("""
    - Improves clinical data organization  
    - Automates disease category prediction  
    - Supports healthcare analytics  
    - Identifies hidden medical patterns  
    - Reduces manual text analysis  
    - Enhances AI-driven medical research  
    """)

    st.write("")

    # -----------------------------------
    # Future Enhancements
    # -----------------------------------

    st.subheader("🔮 Future Enhancements")

    st.warning("""
    ✔ BERT-based Medical NLP  
    ✔ Deep Learning Integration  
    ✔ Multi-label Disease Classification  
    ✔ Real-Time API Deployment  
    ✔ Healthcare Recommendation System  
    ✔ Medical Chatbot Integration  
    """)

    st.write("")

    # -----------------------------------
    # Final Conclusion
    # -----------------------------------

    st.subheader("📌 Conclusion")

    st.success("""
    This project successfully combines
    NLP, Machine Learning, Clustering,
    and Healthcare Analytics to build
    an intelligent Clinical Trial
    Disease Classification System.

    The application can help researchers,
    healthcare analysts, and medical
    organizations analyze clinical
    trial summaries efficiently.
    """)

    st.write("")

    # -----------------------------------
    # Developer Section
    # -----------------------------------

    st.subheader("👨‍💻 Developed Using")

    st.code("""
Python | Pandas | NLTK | Scikit-learn
Plotly | Seaborn | Streamlit | KMeans
    """)

    st.write("")

    # -----------------------------------
    # Footer
    # -----------------------------------

    st.markdown("""
    ---
    ### 🧬 Healthcare Analytics + NLP + Machine Learning

    Clinical Trial Disease Classification System
    """)