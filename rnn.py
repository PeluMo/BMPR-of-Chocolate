import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import skops.io as sio
from sklearn.model_selection import train_test_split, GridSearchCV, learning_curve
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Carregar dataset
df = pd.read_csv("chocolate_bars_DB.csv", sep=';')

# Criar colunas binárias com base nas letras em "ingredients"
df["Beans"] = df["ingredients"].str.contains(r"\bB\b",  na=False).astype(int)
df["Sugar"] = df["ingredients"].str.contains(r"\bS\b",  na=False).astype(int)
df["Sweetener"] = df["ingredients"].str.contains(r"S\*",    na=False).astype(int)
df["Cocoa_Butter"] = df["ingredients"].str.contains(r"\bC\b",  na=False).astype(int)
df["Vanilla"] = df["ingredients"].str.contains(r"\bV\b",  na=False).astype(int)
df["Lecithin"] = df["ingredients"].str.contains(r"\bL\b",  na=False).astype(int)
df["Salt"] = df["ingredients"].str.contains(r"\bSa\b", na=False).astype(int)

# Dropar colunas não necessárias
var1 = "bar_name"
var2 = "review"
var3 = "id"
var4 = "manufacturer"
var5 = "company_location"
var6 = "year_reviewed"
var7 = "ingredients"
var8 = "bean_origin"

ChocoNew = df.drop(
    [var1, var2, var3, var4, var5, var6, var7, var8],
    axis=1
)

print("Preview do dataset final:")
print(ChocoNew.head())

# Definir features e target
target = "rating"
y = ChocoNew[target]
X = ChocoNew.drop(columns=[target])

# Identificar tipos de colunas
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

print("\nColunas categóricas:", cat_cols)
print("Colunas numéricas:", num_cols)

# Preprocessamento
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
    # transforma as entradas em numeros, tornando elas a camada de entrada
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_cols), ("cat", categorical_transformer, cat_cols)
    ]
)

# Treino/teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=41
)

# Criar pipeline com MLP
mlp = MLPRegressor(max_iter=200, random_state=42)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor), ("regressor", mlp)
])

# GridSearch para hiperparâmetros
param_grid = {
    "regressor__hidden_layer_sizes": [(5,), (11,),(18,), (18, 11, 5)],
    "regressor__activation": ["relu", "tanh"],
    "regressor__solver": ["adam", "lbfgs"],
    "regressor__alpha": [0.00001, 0.0001, 0.001, 0.01],
}

grid_search = GridSearchCV(
    pipeline, param_grid, cv=3, scoring="r2", n_jobs=-1, verbose=2
)

print("\nTreinando modelo com GridSearch...")
grid_search.fit(X_train, y_train)

# Melhor modelo
best_model = grid_search.best_estimator_
print("\nMelhores parâmetros encontrados:")
print(grid_search.best_params_)

# Avaliação no conjunto de teste
y_pred = best_model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nMSE no teste: {mse:.4f}")
print(f"R² no teste: {r2:.4f}")

# Curva de aprendizado
train_sizes, train_scores, test_scores = learning_curve(
    best_model, X_train, y_train, cv=3,
    scoring="r2", n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 5)
)

train_scores_mean = np.mean(train_scores, axis=1)
test_scores_mean = np.mean(test_scores, axis=1)

plt.figure(figsize=(8, 6))
plt.plot(train_sizes, train_scores_mean, "o-", label="Treino")
plt.plot(train_sizes, test_scores_mean, "o-", label="Validação")
plt.xlabel("Número de exemplos de treino")
plt.ylabel("Score R²")
plt.title("Curva de Aprendizado do MLP")
plt.legend(loc="best")
plt.grid(True)
plt.show()

# Salvar modelo
joblib.dump(best_model, "mlp_chocolate_model.pkl")
sio.dump(best_model, "mlp_chocolate_model.skops")
print("\nModelo salvo em mlp_chocolate_model.pkl")

# Inferências no dataset inteiro
final_model = best_model

# Predições no dataset completo
y_all_pred = final_model.predict(X)

# DataFrame com comparações
results = ChocoNew.copy()
results["Rating_Real"] = y
results["Rating_Predito"] = y_all_pred

# Mostrar amostra
print("\nExemplo de inferências:")
print(results[["Rating_Real", "Rating_Predito"]].head(20))

# Calcular erro médio absoluto
mae = mean_absolute_error(y, y_all_pred)
print(f"\nErro Médio Absoluto (MAE) no dataset inteiro: {mae:.4f}")

# Salvar resultados
results.to_csv("resultados_inferencias.csv", index=False)
print("Resultados salvos em resultados_inferencias.csv")