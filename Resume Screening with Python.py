# Resume Screening with Python.py
# Converted from Jupyter Notebook

# ============================================================
# Import Libraries
# ============================================================

import pickle
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

# ============================================================
# Load Dataset
# ============================================================

print("Loading dataset...")
df = pd.read_csv('UpdatedResumeDataSet.csv')

print("\nDataset Head:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

# ============================================================
# Exploring Categories
# ============================================================

print("\nCategory Value Counts:")
print(df['Category'].value_counts())

# Plot category distribution
plt.figure(figsize=(15, 5))
sns.countplot(x='Category', data=df)
plt.xticks(rotation=90)
plt.title('Category Distribution (Count Plot)')
plt.tight_layout()
plt.savefig('category_countplot.png')
plt.show()

print("\nUnique Categories:")
print(df['Category'].unique())

# Pie chart
counts = df['Category'].value_counts()
labels = df['Category'].unique()
plt.figure(figsize=(15, 10))
plt.pie(counts, labels=labels, autopct='%1.1f%%', shadow=True, 
        colors=plt.cm.plasma(np.linspace(0, 1, 3)))
plt.title('Category Distribution (Pie Chart)')
plt.tight_layout()
plt.savefig('category_piechart.png')
plt.show()

# ============================================================
# Exploring Resume
# ============================================================

print("\nFirst Category:")
print(df['Category'][0])

print("\nFirst Resume:")
print(df['Resume'][0][:500])  # Print first 500 characters

# ============================================================
# Balance Classes (Categories)
# ============================================================

print("\n" + "="*60)
print("BALANCING CLASSES")
print("="*60)

# Check the original category distribution
print("\nOriginal Category Distribution:")
print(df['Category'].value_counts())

# Get the largest category size
max_size = df['Category'].value_counts().max()

# Perform oversampling
print(f"\nOversampling all categories to size: {max_size}")
balanced_df = df.groupby('Category', group_keys=False).apply(
    lambda x: x.sample(max_size, replace=True)
).reset_index(drop=True)

# Shuffle the dataset
df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

# Check the balanced category distribution
print("\nBalanced Category Distribution (After Oversampling):")
print(df['Category'].value_counts())

# ============================================================
# Cleaning Data
# ============================================================

print("\n" + "="*60)
print("CLEANING DATA")
print("="*60)

def cleanResume(txt):
    """
    Clean resume text by removing:
    1. URLs
    2. RT and cc
    3. Hashtags
    4. Mentions
    5. Special characters
    6. Non-ASCII characters
    7. Extra whitespace
    """
    cleanText = re.sub('http\S+\s', ' ', txt)
    cleanText = re.sub('RT|cc', ' ', cleanText)
    cleanText = re.sub('#\S+\s', ' ', cleanText)
    cleanText = re.sub('@\S+', '  ', cleanText)
    cleanText = re.sub('[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', cleanText)
    cleanText = re.sub(r'[^\x00-\x7f]', ' ', cleanText)
    cleanText = re.sub('\s+', ' ', cleanText)
    return cleanText

# Test cleaning function
test_text = "my #### $ #  #noorsaeed webiste like is this http://heloword and access it @gmain.com"
print(f"\nTest Cleaning:")
print(f"Before: {test_text}")
print(f"After: {cleanResume(test_text)}")

# Apply cleaning to all resumes
print("\nCleaning all resumes...")
df['Resume'] = df['Resume'].apply(lambda x: cleanResume(x))

print("\nCleaned Resume Sample:")
print(df['Resume'][0][:500])

# ============================================================
# Encode Categories
# ============================================================

print("\n" + "="*60)
print("ENCODING CATEGORIES")
print("="*60)

le = LabelEncoder()
le.fit(df['Category'])
df['Category'] = le.transform(df['Category'])

print("\nEncoded Categories:")
print(df.Category.unique())

print("\nCategory Mapping:")
for i, category in enumerate(le.classes_):
    print(f"{i}: {category}")

# ============================================================
# Vectorization
# ============================================================

print("\n" + "="*60)
print("VECTORIZATION")
print("="*60)

tfidf = TfidfVectorizer(stop_words='english')
tfidf.fit(df['Resume'])
requiredText = tfidf.transform(df['Resume'])

print(f"\nTF-IDF Matrix Shape: {requiredText.shape}")
print(f"Number of features: {len(tfidf.get_feature_names_out())}")

# ============================================================
# Splitting Data
# ============================================================

print("\n" + "="*60)
print("SPLITTING DATA")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    requiredText, df['Category'], test_size=0.2, random_state=42
)

print(f"\nTraining set shape: {X_train.shape}")
print(f"Test set shape: {X_test.shape}")
print(f"Training labels shape: {y_train.shape}")
print(f"Test labels shape: {y_test.shape}")

# ============================================================
# Model Training
# ============================================================

print("\n" + "="*60)
print("MODEL TRAINING")
print("="*60)

# Ensure data is dense
X_train = X_train.toarray() if hasattr(X_train, 'toarray') else X_train
X_test = X_test.toarray() if hasattr(X_test, 'toarray') else X_test

# 1. KNeighborsClassifier
print("\n1. Training KNeighborsClassifier...")
knn_model = OneVsRestClassifier(KNeighborsClassifier())
knn_model.fit(X_train, y_train)
y_pred_knn = knn_model.predict(X_test)

print("\nKNeighborsClassifier Results:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_knn):.4f}")
print(f"\nConfusion Matrix:\n{confusion_matrix(y_test, y_pred_knn)}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred_knn)}")

# 2. SVC (Support Vector Classifier)
print("\n2. Training SVC...")
svc_model = OneVsRestClassifier(SVC())
svc_model.fit(X_train, y_train)
y_pred_svc = svc_model.predict(X_test)

print("\nSVC Results:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_svc):.4f}")
print(f"\nConfusion Matrix:\n{confusion_matrix(y_test, y_pred_svc)}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred_svc)}")

# 3. RandomForestClassifier
print("\n3. Training RandomForestClassifier...")
rf_model = OneVsRestClassifier(RandomForestClassifier())
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

print("\nRandomForestClassifier Results:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"\nConfusion Matrix:\n{confusion_matrix(y_test, y_pred_rf)}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred_rf)}")

# ============================================================
# Save Models
# ============================================================

print("\n" + "="*60)
print("SAVING MODELS")
print("="*60)

print("\nSaving pickle files...")
pickle.dump(tfidf, open('tfidf.pkl', 'wb'))
pickle.dump(svc_model, open('clf.pkl', 'wb'))
pickle.dump(le, open("encoder.pkl", 'wb'))

print("✓ tfidf.pkl saved")
print("✓ clf.pkl saved")
print("✓ encoder.pkl saved")

# ============================================================
# Prediction Function
# ============================================================

def pred(input_resume):
    """
    Predict the category of a resume
    
    Args:
        input_resume (str): Raw resume text
        
    Returns:
        str: Predicted category name
    """
    # Preprocess the input text
    cleaned_text = cleanResume(input_resume)
    
    # Vectorize the cleaned text
    vectorized_text = tfidf.transform([cleaned_text])
    
    # Convert sparse matrix to dense
    vectorized_text = vectorized_text.toarray()
    
    # Prediction
    predicted_category = svc_model.predict(vectorized_text)
    
    # Get name of predicted category
    predicted_category_name = le.inverse_transform(predicted_category)
    
    return predicted_category_name[0]

# ============================================================
# Test Predictions
# ============================================================

print("\n" + "="*60)
print("TESTING PREDICTIONS")
print("="*60)

# Test 1: Data Science Resume
myresume1 = """I am a data scientist specializing in machine
learning, deep learning, and computer vision. With
a strong background in mathematics, statistics,
and programming, I am passionate about
uncovering hidden patterns and insights in data.
I have extensive experience in developing
predictive models, implementing deep learning
algorithms, and designing computer vision
systems. My technical skills include proficiency in
Python, Sklearn, TensorFlow, and PyTorch."""

print("\nTest 1 - Data Science Resume:")
print(f"Predicted Category: {pred(myresume1)}")

# Test 2: Health and Fitness Resume
myresume2 = """
Jane Smith is a certified personal trainer with over 5 years of experience in helping individuals achieve their fitness goals. Specializing in weight loss, strength training, and sports conditioning, Jane has developed personalized workout routines for clients of all ages and fitness levels."""

print("\nTest 2 - Health and Fitness Resume:")
print(f"Predicted Category: {pred(myresume2)}")

# Test 3: Network Security Engineer Resume
myresume3 = """
John Doe is an experienced Network Security Engineer with over 7 years of expertise in designing, implementing, and managing network security infrastructures. Specializing in safeguarding critical network systems, John has worked with various organizations to protect against cyber threats, data breaches, and unauthorized access."""

print("\nTest 3 - Network Security Engineer Resume:")
print(f"Predicted Category: {pred(myresume3)}")

# Test 4: Advocate Resume
myresume4 = """
Sarah Williams is a dedicated and skilled advocate with over 10 years of experience in providing legal representation to clients across various sectors, including criminal law, civil litigation, and family law."""

print("\nTest 4 - Advocate Resume:")
print(f"Predicted Category: {pred(myresume4)}")

print("\n" + "="*60)
print("SCRIPT COMPLETED SUCCESSFULLY!")
print("="*60)