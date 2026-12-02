# PROYECTO 5: Predicción de demanda / consumo según la hora y el clima (Regresión)
# Dataset: SeoulBikeData.csv (UCI) - Bicicletas rentadas por hora en Seúl
# (Es el dataset que DataCamp sugiere para replicar "Predecir el consumo energético")

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics

# Cargar los datos (el archivo tiene símbolos como "°", por eso se usa latin-1)
carpeta = os.path.dirname(os.path.abspath(__file__))
datos = pd.read_csv(os.path.join(carpeta, "datos", "SeoulBikeData.csv"), encoding="latin-1")

# Renombrar columnas a español
datos.columns = ["Fecha", "Bicicletas", "Hora", "Temperatura", "Humedad", "Viento",
                 "Visibilidad", "PuntoRocio", "Radiacion", "Lluvia", "Nieve",
                 "Estacion", "Festivo", "DiaFuncional"]

print("Primeros registros:")
print(datos.head())
print("\nCantidad de datos:", len(datos))

# Ingeniería de variables a partir de la fecha
datos["Fecha"] = pd.to_datetime(datos["Fecha"], format="%d/%m/%Y")
datos["Mes"] = datos["Fecha"].dt.month
datos["DiaSemana"] = datos["Fecha"].dt.dayofweek   # 0 = lunes

# Quitar los días en que el servicio no funcionó (0 rentas)
datos = datos[datos["DiaFuncional"] == "Yes"].drop(columns=["DiaFuncional", "Fecha"])

# Codificar categóricas
datos = pd.get_dummies(datos, columns=["Estacion", "Festivo"], drop_first=True, dtype=int)

X = datos.drop("Bicicletas", axis=1)
y = datos["Bicicletas"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=16
)

modelos = {
    "Regresión lineal": LinearRegression(),
    "Bosque aleatorio": RandomForestRegressor(n_estimators=200, random_state=16, n_jobs=-1),
}
for nombre, modelo in modelos.items():
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    print(f"\n--- {nombre} ---")
    print("R2  :", round(metrics.r2_score(y_test, pred), 4))
    print("MAE :", round(metrics.mean_absolute_error(y_test, pred), 1), "bicicletas")

bosque = modelos["Bosque aleatorio"]

# Gráfica: demanda promedio por hora (real vs. predicha)
comparacion = pd.DataFrame({
    "Hora": X_test["Hora"],
    "Real": y_test,
    "Predicha": bosque.predict(X_test),
}).groupby("Hora").mean()
comparacion.plot(marker="o")
plt.ylabel("Bicicletas rentadas (promedio)")
plt.title("Demanda por hora: real vs. predicha")
plt.grid(True)
plt.show()

# Variables más importantes
importancia = pd.Series(bosque.feature_importances_, index=X.columns)
print("\nVariables más importantes:")
print(importancia.sort_values(ascending=False).head(5).round(3))

# Predicción para una hora concreta
ejemplo = X_test.iloc[[0]]
print("\nEjemplo:", ejemplo[["Hora", "Temperatura", "Humedad", "Mes"]].iloc[0].to_dict())
print("Bicicletas reales:", y_test.iloc[0],
      "| Predichas:", round(bosque.predict(ejemplo)[0]))
