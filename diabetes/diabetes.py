
# Predicción de diabetes con Regresión Logística
# Basado en el tutorial de DataCamp: "Understanding Logistic Regression in Python"

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.metrics import classification_report

# Cargar los datos (dataset Pima Indians Diabetes)
ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diabetes.csv")
datos = pd.read_csv(ruta)

print("Primeros registros:")
print(datos.head())

# SELECCIÓN DE VARIABLES (como en el tutorial: sin SkinThickness)
columnas = ["Pregnancies", "Insulin", "BMI", "Age",
            "Glucose", "BloodPressure", "DiabetesPedigreeFunction"]
X = datos[columnas]          # Variables independientes
y = datos["Outcome"]         # Variable objetivo (0 = sin diabetes, 1 = con diabetes)

print("\nCantidad de datos:", len(datos))
print("\nValores de Outcome:")
print(y.value_counts())

# Dividir los datos: 75% entrenamiento, 25% prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=16
)

# Crear y entrenar el modelo
modelo = LogisticRegression(random_state=16, max_iter=1000)
modelo.fit(X_train, y_train)
print("\nModelo entrenado correctamente")

# Realizar predicciones con los datos de prueba
y_pred = modelo.predict(X_test)

# MATRIZ DE CONFUSIÓN
matriz = metrics.confusion_matrix(y_test, y_pred)
print("\nMatriz de confusión:")
print(matriz)

nombres_clases = ["Sin diabetes", "Con diabetes"]
fig, ax = plt.subplots()
sns.heatmap(pd.DataFrame(matriz), annot=True, cmap="YlGnBu", fmt="g",
            xticklabels=nombres_clases, yticklabels=nombres_clases)
ax.xaxis.set_label_position("top")
plt.title("Matriz de confusión", y=1.1)
plt.ylabel("Valor real")
plt.xlabel("Valor predicho")
plt.tight_layout()
plt.show()

# MÉTRICAS
print("\nExactitud (accuracy):", round(metrics.accuracy_score(y_test, y_pred), 4))
print("Precisión (precision):", round(metrics.precision_score(y_test, y_pred), 4))
print("Sensibilidad (recall):", round(metrics.recall_score(y_test, y_pred), 4))

# REPORTE DE CLASIFICACIÓN
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred, target_names=nombres_clases))

# CURVA ROC Y AUC
probabilidades = modelo.predict_proba(X_test)[:, 1]
fpr, tpr, _ = metrics.roc_curve(y_test, probabilidades)
auc = metrics.roc_auc_score(y_test, probabilidades)
print("AUC:", round(auc, 4))

plt.plot(fpr, tpr, label="AUC = " + str(round(auc, 2)))
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("Tasa de falsos positivos")
plt.ylabel("Tasa de verdaderos positivos")
plt.title("Curva ROC")
plt.legend(loc=4)
plt.show()

# DATOS DE UNA PERSONA NUEVA
print("\n--- Predicción para una persona nueva ---")
embarazos = float(input("Número de embarazos: "))
glucosa = float(input("Glucosa: "))
presion = float(input("Presión arterial: "))
insulina = float(input("Insulina: "))
imc = float(input("IMC: "))
pedigree = float(input("Función de pedigrí de diabetes: "))
edad = float(input("Edad: "))

persona = pd.DataFrame([{
    "Pregnancies": embarazos,
    "Insulin": insulina,
    "BMI": imc,
    "Age": edad,
    "Glucose": glucosa,
    "BloodPressure": presion,
    "DiabetesPedigreeFunction": pedigree,
}])[columnas]

# PREDICCIÓN
prediccion = modelo.predict(persona)
probabilidad = modelo.predict_proba(persona)[0][1]

print("\nProbabilidad de diabetes:", round(probabilidad * 100, 2), "%")
if prediccion[0] == 1:
    print("Predicción: Tiene diabetes")
else:
    print("Predicción: No tiene diabetes")
