import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

# Load Dataset

df = pd.read_csv("loan_prediction.csv")

print("Dataset Shape :", df.shape)

# ------------------------
# Handling Missing Values
# ------------------------

for col in df.columns:

    if df[col].dtype == 'object':
        df[col].fillna(df[col].mode()[0], inplace=True)

    else:
        df[col].fillna(df[col].median(), inplace=True)

# ------------------------
# Drop Loan_ID
# ------------------------

if "Loan_ID" in df.columns:
    df.drop("Loan_ID", axis=1, inplace=True)

# ------------------------
# Encode Categorical Data
# ------------------------

encoder = LabelEncoder()

for col in df.columns:

    if df[col].dtype == 'object':
        df[col] = encoder.fit_transform(df[col])

# ------------------------
# Split Data
# ------------------------

X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

joblib.dump(X.columns.tolist(), "columns.pkl")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ------------------------
# Base Learners
# ------------------------

dt = DecisionTreeClassifier(random_state=42)

knn = KNeighborsClassifier(n_neighbors=5)

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# ------------------------
# Individual Performance
# ------------------------

print("\nINDIVIDUAL MODEL RESULTS\n")

models = {
    "Decision Tree": dt,
    "KNN": knn,
    "Random Forest": rf
}

for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)

    print(f"{name}: {acc*100:.2f}%")

# ------------------------
# Stacking Classifier
# ------------------------

stack_model = StackingClassifier(
    estimators=[
        ('dt', dt),
        ('knn', knn),
        ('rf', rf)
    ],
    final_estimator=LogisticRegression()
)

# ------------------------
# Train
# ------------------------

stack_model.fit(X_train, y_train)

# ------------------------
# Evaluate
# ------------------------

prediction = stack_model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("\nSTACKING CLASSIFIER RESULT")
print("--------------------------")
print(f"Accuracy : {accuracy*100:.2f}%")

print("\nClassification Report")
print(classification_report(y_test, prediction))

# ------------------------
# Save Model
# ------------------------

joblib.dump(
    stack_model,
    "stacking_model.pkl"
)

print("\nModel Saved Successfully")