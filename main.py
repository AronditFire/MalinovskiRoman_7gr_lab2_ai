from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "train.csv"

df = pd.read_csv(DATASET_PATH)

df["GroupId"] = df["PassengerId"].str.split("_").str[0]

df["GroupSize"] = df.groupby("GroupId")["PassengerId"].transform("count")

# Разбиваем столбец Cabin на три части: палуба, номер каюты и сторона.
cabin_parts = df["Cabin"].str.split("/", expand=True)


df["CabinDeck"] = cabin_parts[0] #1

df["CabinNum"] = pd.to_numeric(cabin_parts[1], errors="coerce") #2

df["CabinSide"] = cabin_parts[2] #3

df = df.drop(columns=["PassengerId", "Cabin", "Name"]) #delete




# 1) ЗАДАЧА РЕГРЕССИИ

X_reg = df.drop(columns=["Age"])
y_reg = df["Age"]

reg_mask = y_reg.notna()

X_reg = X_reg.loc[reg_mask]
y_reg = y_reg.loc[reg_mask]


categorical_reg_columns = X_reg.select_dtypes(include=["object", "string", "bool"]).columns.tolist()
numeric_reg_columns     = X_reg.select_dtypes(include=["number"]).columns.tolist()

numeric_reg_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_reg_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

reg_preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_reg_transformer, numeric_reg_columns),
    ("cat", categorical_reg_transformer, categorical_reg_columns),
])

X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg,
    y_reg,
    test_size=0.2,
    random_state=42,
)

linear_regression_model = Pipeline(steps=[
    ("preprocessor", reg_preprocessor),
    ("model", LinearRegression()),
])

linear_regression_model.fit(X_reg_train, y_reg_train)

y_reg_pred = linear_regression_model.predict(X_reg_test)

reg_mse = mean_squared_error(y_reg_test, y_reg_pred)

reg_rmse = np.sqrt(reg_mse)

reg_mae = mean_absolute_error(y_reg_test, y_reg_pred)

ridge_regression_model = Pipeline(steps=[
    ("preprocessor", reg_preprocessor),
    ("model", Ridge(alpha=1.0)), # альфа - это сила штрафа.
])

ridge_regression_model.fit(X_reg_train, y_reg_train)

y_reg_pred_ridge = ridge_regression_model.predict(X_reg_test)

# MSE
ridge_mse = mean_squared_error(y_reg_test, y_reg_pred_ridge)

# RMSE
ridge_rmse = np.sqrt(ridge_mse)

# MAE
ridge_mae = mean_absolute_error(y_reg_test, y_reg_pred_ridge)




# 2) ЗАДАЧА КЛАССИФИКАЦИИ
X_clf = df.drop(columns=["Transported"])

y_clf = df["Transported"].astype(int)

categorical_clf_columns = X_clf.select_dtypes(include=["object", "string", "bool"]).columns.tolist()
numeric_clf_columns     = X_clf.select_dtypes(include=["number"]).columns.tolist()

# обработка числовых столбцов для классификации.
numeric_clf_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# обработка категориальных столбцов для классификации.
categorical_clf_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

clf_preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_clf_transformer, numeric_clf_columns),
    ("cat", categorical_clf_transformer, categorical_clf_columns),
])

X_clf_train, X_clf_test, y_clf_train, y_clf_test = train_test_split(
    X_clf,
    y_clf,
    test_size=0.2,
    random_state=42,
)

# Собираем пайплайн для логистической регрессии.
logistic_regression_model = Pipeline(steps=[
    ("preprocessor", clf_preprocessor),
    ("model", LogisticRegression(max_iter=2000)),
])

logistic_regression_model.fit(X_clf_train, y_clf_train)
y_clf_pred = logistic_regression_model.predict(X_clf_test)

# accuracy
clf_accuracy = accuracy_score(y_clf_test, y_clf_pred)

# precision
clf_precision = precision_score(y_clf_test, y_clf_pred)

# recall
clf_recall = recall_score(y_clf_test, y_clf_pred)

# F1
clf_f1 = f1_score(y_clf_test, y_clf_pred)

clf_cm = confusion_matrix(y_clf_test, y_clf_pred)

clf_report = classification_report(y_clf_test, y_clf_pred)

plt.figure(figsize=(5, 4))
sns.heatmap(clf_cm, annot=True, fmt="d", cmap="bwr")

plt.title("Confusion matrix")
plt.ylabel("True label")
plt.xlabel("Predicted label")
plt.tight_layout()
plt.savefig(BASE_DIR / "confusion_matrix.png")

plt.close()

# ВЫВОД РЕЗУЛЬТАТОВ
print("=== РЕГРЕССИЯ: предсказание Age ===")
print(f"Linear Regression MSE: {reg_mse:.6f}")
print(f"Linear Regression RMSE: {reg_rmse:.6f}")
print(f"Linear Regression MAE: {reg_mae:.6f}")
print()
print("=== УЛУЧШЕНИЕ РЕГРЕССИИ: Ridge ===")
print(f"Ridge Regression MSE: {ridge_mse:.6f}")
print(f"Ridge Regression RMSE: {ridge_rmse:.6f}")
print(f"Ridge Regression MAE: {ridge_mae:.6f}")
print()
print("=== КЛАССИФИКАЦИЯ: предсказание Transported ===")
print(f"Accuracy: {clf_accuracy:.6f}")
print(f"Precision: {clf_precision:.6f}")
print(f"Recall: {clf_recall:.6f}")
print(f"F1-score: {clf_f1:.6f}")
print()
print("Confusion matrix:")
print(clf_cm)
print()
print("Classification report:")
print(clf_report)
print("Файл confusion_matrix.png сохранен.")