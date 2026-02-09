import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load data and model
df = pd.read_csv('data/telecom_churn.csv')
model = joblib.load('models/churn_model.pkl')
state_encoder = joblib.load('models/state_encoder.pkl')

# 2. Preprocess (Notice the spaces in column names here)
df.drop('phone number', axis=1, inplace=True)
df['state'] = state_encoder.transform(df['state'])
df['international plan'] = df['international plan'].map({'yes': 1, 'no': 0})
df['voice mail plan'] = df['voice mail plan'].map({'yes': 1, 'no': 0})
df['churn'] = df['churn'].astype(int)

X = df.drop('churn', axis=1)
y = df['churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Get Predictions
y_pred = model.predict(X_test)

# 4. Generate Metrics
print("--- Model Performance ---")
print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.2f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 5. Plot Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png')
print("\nEvaluation complete! Accuracy and Confusion Matrix are ready.")