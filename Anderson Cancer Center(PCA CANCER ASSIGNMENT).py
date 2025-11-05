#!/usr/bin/env python
# coding: utf-8

# In[6]:


# Import packages and dataset

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import pandas as pd


#PCA Implementation:

#Utilize PCA to demonstrate how essential variables can be acquired from the cancer dataset available

# Set random seed for reproducibility
np.random.seed(40)

# 1. Load the Breast Cancer dataset
data = load_breast_cancer()
X = data.data
y = data.target
feature_names = data.feature_names
target_names = data.target_names

print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
print(f"Classes: {target_names}")

# 2. Standardize the features (important for PCA)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


#Dimensionality Reduction:

#Reduce the dataset into 2 PCA components for the project.

#Apply PCA to reduce to 2 components
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print(f"\nExplained variance ratio: {pca.explained_variance_ratio_}")
print(f"Total variance explained by 2 components: {pca.explained_variance_ratio_.sum():.4f}")

# Visualize the 2D PCA projection
plt.figure(figsize=(8, 6))
colors = ['#1f77b4', '#ff7f0e']
for i, target_name in enumerate(target_names):
    plt.scatter(X_pca[y == i, 0], X_pca[y == i, 1],
                label=target_name, c=colors[i], alpha=0.8, edgecolor='k')
plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
plt.title('Breast Cancer Dataset - PCA (2 Components)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('pca_2d_projection.png')
plt.show()

# BONUS: Logistic Regression on PCA-reduced data
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.3, random_state=42, stratify=y)

log_reg = LogisticRegression(random_state=42)
log_reg.fit(X_train, y_train)

y_pred = log_reg.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nBonus: Logistic Regression Accuracy on 2D PCA data: {accuracy:.4f}")

# Detailed classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
plt.title('Confusion Matrix (PCA + Logistic Regression)')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()

# Feature contributions to PCs (for understanding)
components_df = pd.DataFrame(
    pca.components_.T,
    columns=['PC1', 'PC2'],
    index=feature_names
)

print("\n" + "="*50)
print("FEATURE CONTRIBUTIONS TO PRINCIPAL COMPONENTS")
print("="*50)

# Top 5 contributors (highest absolute loading)
print("\nTop 5 features contributing to PC1 (highest |loading|):")
print(components_df['PC1'].abs().sort_values(ascending=False).head())

print("\nBottom 5 features contributing to PC1 (lowest |loading|):")
print(components_df['PC1'].abs().nsmallest(5))

print("\nTop 5 features contributing to PC2 (highest |loading|):")
print(components_df['PC2'].abs().sort_values(ascending=False).head())

print("\nBottom 5 features contributing to PC2 (lowest |loading|):")
print(components_df['PC2'].abs().nsmallest(5))


# In[ ]:




