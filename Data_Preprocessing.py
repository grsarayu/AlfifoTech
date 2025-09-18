import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
iris = load_iris(as_frame=True)
df = iris.frame   # Pandas DataFrame
print("Original DataFrame Shape:", df.shape)
print(df.head())
X = df.drop(columns=["target"])
y = df["target"]
num_features = X.columns
cat_features = []
from sklearn.impute import SimpleImputer
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),   # not needed here but job-ready
    ("scaler", StandardScaler())
])
preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_features)
])
X_processed = preprocessor.fit_transform(X)
print("\nProcessed Feature Shape:", X_processed.shape)
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y, test_size=0.2, random_state=42, stratify=y
)

print("Train Shape:", X_train.shape, " Test Shape:", X_test.shape)
