# Proyectos de Machine Learning en Python

Proyectos de aprendizaje automático para principiantes, basados en
[DataCamp: proyectos de machine learning para todos los niveles](https://www.datacamp.com/es/blog/machine-learning-projects-for-all-levels)
y en el tutorial de [regresión logística en Python](https://www.datacamp.com/es/tutorial/understanding-logistic-regression-python).

## Requisitos

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Proyectos

| # | Script | Dataset | Problema | Modelos | Resultado |
|---|--------|---------|----------|---------|-----------|
| 0 | `diabetes/diabetes.py` | Pima Indians Diabetes (768) | ¿Tiene diabetes? | Regresión logística | Exactitud 82 %, AUC 0.88 |
| 1 | `01_costos_seguro.py` | `insurance.csv` (1,338) | Costo del seguro médico | Regresión lineal, Bosque aleatorio | R² 0.82 |
| 2 | `02_aprobacion_tarjetas.py` | UCI Credit Approval `crx.data` (690) | ¿Se aprueba la tarjeta? | Regresión logística + GridSearchCV | Exactitud 85.5 % |
| 3 | `03_calidad_vino.py` | UCI Wine Quality – tinto (1,599) | Calidad del vino (0–10) | Regresión logística, Bosque aleatorio | Exactitud 67 % |
| 4 | `04_recomendacion_cultivos.py` | Crop Recommendation (2,200) | Cultivo adecuado (22 clases) | Regresión logística, Bosque aleatorio | Exactitud 99.5 % |
| 5 | `05_demanda_bicicletas.py` | UCI Seoul Bike Sharing (8,760) | Bicicletas rentadas por hora | Regresión lineal, Bosque aleatorio | R² 0.94 |

## Cómo ejecutar

```bash
python 01_costos_seguro.py
python diabetes/diabetes.py   # pide los datos de una persona nueva al final
```

Cada script imprime sus métricas y muestra al menos una gráfica.

## Fuentes de los datos

- Diabetes: [plotly/datasets](https://github.com/plotly/datasets/blob/master/diabetes.csv)
- Seguros: [stedy/Machine-Learning-with-R-datasets](https://github.com/stedy/Machine-Learning-with-R-datasets)
- Tarjetas de crédito: [UCI Credit Approval](https://archive.ics.uci.edu/dataset/27/credit+approval)
- Vino: [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)
- Cultivos: [Gladiator07/Harvestify](https://github.com/Gladiator07/Harvestify)
- Bicicletas: [UCI Seoul Bike Sharing Demand](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand)
