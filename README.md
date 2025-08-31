# Decision Tree Classifier for Mushroom Classification

## 📋 Project Overview
This project implements a Decision Tree classifier to predict the edibility of mushrooms based on their physical characteristics. The dataset contains 8124 instances with 23 categorical features describing various attributes of mushrooms.

## 🍄 Dataset Information
- **Source**: mushrooms.csv
- **Samples**: 8124 mushroom instances
- **Features**: 23 categorical attributes describing mushroom characteristics
- **Target**: Binary classification (edible vs poisonous)

## 🛠️ Technologies Used
- Python 3
- Pandas & NumPy (Data manipulation)
- Scikit-learn (Machine learning models)
- Matplotlib & Seaborn (Data visualization)

### Feature Examples:
- cap-shape, cap-surface, cap-color
- bruises, odor, gill-attachment
- stalk-shape, stalk-root, stalk-surface-above-ring
- veil-type, veil-color, ring-number
- spore-print-color, population, habitat

## 🚀 Implementation Steps

### 1. Import Required Libraries
```python
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
```

### 2. Load and Explore Data
```python
df = pd.read_csv('/content/mushrooms.csv')
df.head()
df.shape
df.info()
df.dtypes
df.value_counts()
```

### 3. Data Preprocessing
```python
# Separate features and target variable
x = df.drop('class', axis=1)
y = df['class']

# Split data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# One-hot encode categorical features
x_train_encoded = pd.get_dummies(x_train)
x_test_encoded = pd.get_dummies(x_test)

# Align columns between train and test sets
x_train_encoded, x_test_encoded = x_train_encoded.align(x_test_encoded, join='inner', axis=1, fill_value=0)
```

### 4. Model Training and Evaluation
```python
# Initialize and train Decision Tree classifier
clf = DecisionTreeClassifier()
clf.fit(x_train_encoded, y_train)

# Make predictions
y_pred = clf.predict(x_test_encoded)

# Evaluate model performance
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
```

### 5. Visualization
```python
# Visualize the decision tree
plt.figure(figsize=(15,10))
plot_tree(clf, feature_names=x_train_encoded.columns.tolist(), 
          class_names=clf.classes_.tolist(), filled=True)
plt.show()
```

## 📊 Results
The Decision Tree classifier achieved:
- **100% Accuracy** on the test set
- Perfect classification with no misclassifications
- Precision, Recall, and F1-score of 1.0 for both classes

## 🎯 Key Insights
- The dataset is perfectly separable using the available features
- Decision Trees can achieve perfect performance on this classification task
- Feature encoding and preprocessing are crucial for categorical data
- The model demonstrates the importance of mushroom characteristics in determining edibility
