import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer

# Load data from library
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

# 1. Visualization: Correlation Heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(df.iloc[:, :10].corr(), annot=True, cmap='coolwarm') # Top 10 features
plt.title('Breast Cancer Feature Correlation')
plt.savefig('cancer_correlation.png')

# 2. Visualization: Target Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='target', data=df, palette='Set2')
plt.title('Malignant (0) vs Benign (1)')
plt.savefig('cancer_distribution.png')

print("Cancer EDA complete. Graphs saved!")