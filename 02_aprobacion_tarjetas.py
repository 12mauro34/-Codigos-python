# PROYECTO 2: Predicción de aprobación de tarjetas de crédito
# Dataset: crx.data (UCI Credit Approval). Columnas anonimizadas A1..A15, A16 = aprobado (+) / rechazado (-)
# Técnicas: valores faltantes, codificación de categóricas, escalado,
#           regresión logística y búsqueda de hiperparámetros con GridSearchCV

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
from sklearn.metrics import classification_report

# Cargar los datos (el archivo no tiene encabezados y usa "?" para datos faltantes)
carpeta = os.path.dirname(os.path.abspath(__file__))
columnas = [f"A{i}" for i in range(1, 17)]
datos = pd.read_csv(os.path.join(carpeta, "datos", "crx.data"),
                    header=None, names=columnas, na_values="?")

print("Primeros registros:")
print(datos.head())
print("\nCantidad de datos:", len(datos))
print("\nValores faltantes por columna:")
print(datos.isnull().sum()[datos.isnull().sum() > 0])

# Variable objetivo: 1 = aprobado, 0 = rechazado
y = (datos["A16"] == "+").astype(int)
X = datos.drop("A16", axis=1)
print("\nAprobados / rechazados:")
print(y.value_counts())

# Dividir ANTES de imputar, para no filtrar información del conjunto de prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=16, stratify=y
)

# Rellenar valores faltantes: numéricos con la media, categóricos con la moda
numericas = X_train.select_dtypes(include="number").columns
categoricas = X_train.select_dtypes(exclude="number").columns
for col in numericas:
    media = X_train[col].mean()
    X_train[col] = X_train[col].fillna(media)
    X_test[col] = X_test[col].fillna(media)
for col in categoricas:
    moda = X_train[col].mode()[0]
    X_train[col] = X_train[col].fillna(moda)
    X_test[col] = X_test[col].fillna(moda)

# Codificar categóricas (one-hot) y alinear columnas entre entrenamiento y prueba
X_train = pd.get_dummies(X_train, dtype=int)
X_test = pd.get_dummies(X_test, dtype=int).reindex(columns=X_train.columns, fill_value=0)

# Escalar los valores entre 0 y 1
escalador = MinMaxScaler()
X_train_esc = escalador.fit_transform(X_train)
X_test_esc = escalador.transform(X_test)

# Regresión logística básica
modelo = LogisticRegression(max_iter=1000)
modelo.fit(X_train_esc, y_train)
print("\nExactitud modelo básico:",
      round(metrics.accuracy_score(y_test, modelo.predict(X_test_esc)), 4))

# Búsqueda de los mejores hiperparámetros con GridSearchCV
parametros = {
    "C": [0.01, 0.1, 1, 10, 100],
    "max_iter": [100, 200, 500],
}
busqueda = GridSearchCV(LogisticRegression(), parametros, cv=5)
busqueda.fit(X_train_esc, y_train)
print("\nMejores parámetros:", busqueda.best_params_)
print("Mejor exactitud en validación cruzada:", round(busqueda.best_score_, 4))

mejor = busqueda.best_estimator_
y_pred = mejor.predict(X_test_esc)
print("Exactitud en prueba con el mejor modelo:",
      round(metrics.accuracy_score(y_test, y_pred), 4))

# Matriz de confusión y reporte
matriz = metrics.confusion_matrix(y_test, y_pred)
print("\nMatriz de confusión:")
print(matriz)
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred, target_names=["Rechazada", "Aprobada"]))

sns.heatmap(matriz, annot=True, fmt="g", cmap="Blues",
            xticklabels=["Rechazada", "Aprobada"], yticklabels=["Rechazada", "Aprobada"])
plt.xlabel("Predicho")
plt.ylabel("Real")
plt.title("Aprobación de tarjetas de crédito")
plt.show()
