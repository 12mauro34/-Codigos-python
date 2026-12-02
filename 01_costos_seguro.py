# PROYECTO 1: Predicción de los costos de un seguro médico (Regresión)
# Dataset: insurance.csv  (edad, sexo, IMC, hijos, fumador, región -> costo)

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics

# Cargar los datos
carpeta = os.path.dirname(os.path.abspath(__file__))
datos = pd.read_csv(os.path.join(carpeta, "datos", "insurance.csv"))

print("Primeros registros:")
print(datos.head())
print("\nCantidad de datos:", len(datos))
print("\nValores nulos por columna:")
print(datos.isnull().sum())

# Convertir variables categóricas a números (one-hot encoding)
datos_num = pd.get_dummies(datos, columns=["sex", "smoker", "region"],
                           drop_first=True, dtype=int)

X = datos_num.drop("charges", axis=1)   # Variables independientes
y = datos_num["charges"]                # Variable a predecir: costo del seguro

# Dividir los datos: 75% entrenamiento, 25% prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=16
)

# Entrenar dos modelos para comparar
modelos = {
    "Regresión lineal": LinearRegression(),
    "Bosque aleatorio": RandomForestRegressor(n_estimators=200, random_state=16),
}

for nombre, modelo in modelos.items():
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    print(f"\n--- {nombre} ---")
    print("R2  :", round(metrics.r2_score(y_test, y_pred), 4))
    print("MAE : $", round(metrics.mean_absolute_error(y_test, y_pred), 2))

# Gráfica: valores reales vs. predichos (mejor modelo)
mejor = modelos["Bosque aleatorio"]
y_pred = mejor.predict(X_test)
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y.min(), y.max()], [y.min(), y.max()], linestyle="--", color="red")
plt.xlabel("Costo real")
plt.ylabel("Costo predicho")
plt.title("Costos de seguro: real vs. predicho")
plt.show()

# Importancia de cada variable
importancia = pd.Series(mejor.feature_importances_, index=X.columns).sort_values()
print("\nImportancia de las variables:")
print(importancia.sort_values(ascending=False))

# Predicción para una persona nueva
persona = pd.DataFrame([{
    "age": 35, "bmi": 28.5, "children": 2,
    "sex_male": 1, "smoker_yes": 1,
    "region_northwest": 0, "region_southeast": 1, "region_southwest": 0,
}])[X.columns]
print("\nPersona nueva: 35 años, hombre, IMC 28.5, 2 hijos, fumador, región sureste")
print("Costo estimado del seguro: $", round(mejor.predict(persona)[0], 2))
