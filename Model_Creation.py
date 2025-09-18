from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
from sklearn import tree

# Load Iris dataset
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Pipeline for Logistic Regression with GridSearchCV
lr_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('lr', LogisticRegression(max_iter=1000))
])
lr_params = {
    'lr__C': [0.01, 0.1, 1, 10],
    'lr__solver': ['lbfgs', 'saga']
}
lr_grid = GridSearchCV(lr_pipeline, lr_params, cv=5)
lr_grid.fit(X_train, y_train)
print("Best Logistic Regression Params:", lr_grid.best_params_)
print("Logistic Regression Classification Report:")
print(classification_report(y_test, lr_grid.predict(X_test)))

# Pipeline for Decision Tree with GridSearchCV
dt_pipeline = Pipeline([
    ('dt', DecisionTreeClassifier())
])
dt_params = {
    'dt__max_depth': [2, 3, 4, 5, None],
    'dt__criterion': ['gini', 'entropy']
}
dt_grid = GridSearchCV(dt_pipeline, dt_params, cv=5)
dt_grid.fit(X_train, y_train)
print("\nBest Decision Tree Params:", dt_grid.best_params_)
print("Decision Tree Classification Report:")
print(classification_report(y_test, dt_grid.predict(X_test)))

# Visualize the best Decision Tree
plt.figure(figsize=(10, 6))
tree.plot_tree(dt_grid.best_estimator_.named_steps['dt'], feature_names=iris.feature_names, class_names=iris.target_names, filled=True)
plt.title("Best Decision Tree")
plt.show()
