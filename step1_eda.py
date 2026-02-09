import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load the data
df = pd.read_csv('data/telecom_churn.csv')

# 2. Basic Inspection
print("--- Dataset Overview ---")
print(df.head())

# 3. Data Cleaning for YOUR specific dataset
# We don't need 'phone number' for prediction (it's just an ID)
if 'phone number' in df.columns:
    df.drop('phone number', axis=1, inplace=True)

# 4. Handle Categorical Data (Changing 'yes'/'no' to 1/0)
# This is necessary for the ML model to understand the data
df['international plan'] = df['international plan'].map({'yes': 1, 'no': 0})
df['voice mail plan'] = df['voice mail plan'].map({'yes': 1, 'no': 0})
df['churn'] = df['churn'].astype(int) # Converts True/False to 1/0

# 5. Check for missing values
print("\nMissing Values:\n", df.isnull().sum())

# 6. Visualization
plt.figure(figsize=(6, 4))
sns.countplot(x='churn', data=df, palette='magma')
plt.title('Count of Churn (0 = Stayed, 1 = Left)')
plt.savefig('churn_distribution.png')
print("\nSuccess! Visualization saved as 'churn_distribution.png'")