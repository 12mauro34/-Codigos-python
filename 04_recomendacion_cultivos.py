# PROYECTO 4: Modelización predictiva para la agricultura (Recomendación de cultivos)
# Dataset: crop_recommendation.csv. Nitrógeno (N), Fósforo (P), Potasio (K), temperatura,
#          humedad, pH, lluvia -> cultivo adecuado (22 cultivos)
# Idea del proyecto de DataCamp: encontrar la variable MÁS predictiva por sí sola

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics

# Cargar los datos
carpeta = os.path.dirname(os.path.abspath(__file__))
datos = pd.read_csv(os.path.join(carpeta, "datos", "crop_recommendation.csv"))

print("Primeros registros:")
print(datos.head())
print("\nCantidad de datos:", len(datos))
print("Cultivos:", datos["label"].nunique())
print(sorted(datos["label"].unique()))

X = datos.drop("label", axis=1)
y = datos["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# PASO 1: Evaluar cada variable de forma individual con regresión logística
print("\nF1 (ponderado) usando UNA sola variable:")
resultados = {}
for variable in X.columns:
    modelo = LogisticRegression(max_iter=2000)
    modelo.fit(X_train[[variable]], y_train)
    pred = modelo.predict(X_test[[variable]])
    resultados[variable] = metrics.f1_score(y_test, pred, average="weighted")
    print(f"  {variable:12s}: {resultados[variable]:.4f}")

mejor_variable = max(resultados, key=resultados.get)
print("\nVariable más predictiva:", mejor_variable)

pd.Series(resultados).sort_values().plot(kind="barh", color="green")
plt.xlabel("F1 ponderado")
plt.title("Poder predictivo de cada variable (por separado)")
plt.tight_layout()
plt.show()

# PASO 2: Modelo con TODAS las variables
escalador = StandardScaler()
X_train_esc = escalador.fit_transform(X_train)
X_test_esc = escalador.transform(X_test)

logistica = LogisticRegression(max_iter=2000)
logistica.fit(X_train_esc, y_train)
print("\nExactitud Regresión logística (todas las variables):",
      round(metrics.accuracy_score(y_test, logistica.predict(X_test_esc)), 4))

bosque = RandomForestClassifier(n_estimators=200, random_state=42)
bosque.fit(X_train, y_train)
print("Exactitud Bosque aleatorio (todas las variables):  ",
      round(metrics.accuracy_score(y_test, bosque.predict(X_test)), 4))

# Recomendación para un terreno nuevo
terreno = pd.DataFrame([{
    "N": 90, "P": 40, "K": 40, "temperature": 24,
    "humidity": 80, "ph": 6.5, "rainfall": 200,
}])[X.columns]
print("\nTerreno nuevo:", terreno.iloc[0].to_dict())
print("Cultivo recomendado:", bosque.predict(terreno)[0])
