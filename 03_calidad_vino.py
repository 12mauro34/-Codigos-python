# PROYECTO 3: Predicción de la calidad del vino (Clasificación)
# Dataset: winequality-red.csv (UCI). 11 propiedades fisicoquímicas -> calidad (escala 0 a 10)

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics
from sklearn.metrics import classification_report

# Cargar los datos (el archivo usa ";" como separador)
carpeta = os.path.dirname(os.path.abspath(__file__))
datos = pd.read_csv(os.path.join(carpeta, "datos", "winequality-red.csv"), sep=";")

print("Primeros registros:")
print(datos.head())
print("\nCantidad de datos:", len(datos))
print("\nDistribución de la calidad:")
print(datos["quality"].value_counts().sort_index())

# Correlación de cada propiedad con la calidad
print("\nCorrelación con la calidad:")
print(datos.corr()["quality"].drop("quality").sort_values(ascending=False).round(3))

X = datos.drop("quality", axis=1)
y = datos["quality"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=16, stratify=y
)

# Escalar (importante para la regresión logística)
escalador = StandardScaler()
X_train_esc = escalador.fit_transform(X_train)
X_test_esc = escalador.transform(X_test)

# Modelo 1: Regresión logística multiclase (como sugiere DataCamp)
logistica = LogisticRegression(max_iter=2000)
logistica.fit(X_train_esc, y_train)
pred_log = logistica.predict(X_test_esc)
print("\nExactitud Regresión logística:", round(metrics.accuracy_score(y_test, pred_log), 4))

# Modelo 2: Bosque aleatorio para comparar
bosque = RandomForestClassifier(n_estimators=300, random_state=16)
bosque.fit(X_train, y_train)
pred_bos = bosque.predict(X_test)
print("Exactitud Bosque aleatorio:   ", round(metrics.accuracy_score(y_test, pred_bos), 4))

print("\nReporte de clasificación (Bosque aleatorio):")
print(classification_report(y_test, pred_bos, zero_division=0))

# Matriz de confusión
etiquetas = sorted(y.unique())
matriz = metrics.confusion_matrix(y_test, pred_bos, labels=etiquetas)
sns.heatmap(matriz, annot=True, fmt="g", cmap="Reds",
            xticklabels=etiquetas, yticklabels=etiquetas)
plt.xlabel("Calidad predicha")
plt.ylabel("Calidad real")
plt.title("Calidad del vino - Matriz de confusión")
plt.show()

# Predicción para un vino nuevo (tomamos un vino del conjunto de prueba)
vino = X_test.iloc[[0]]
print("\nVino de ejemplo:")
print(vino.T)
print("Calidad real:", y_test.iloc[0], "| Calidad predicha:", bosque.predict(vino)[0])
