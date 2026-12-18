# %% [markdown]
# # Evaluación Final Transversal: Caso TransDragón
# En esta primera parte cargamos las librerías y probamos el entorno.

# ½½# Analaisis de los datos
# Procedemos a visalizar uno de los datasets
import pandas as pd
import numpy as np
#incialiazacion de variables
df_trayectoria_1 = pd.read_csv("data/datos_ET_TLY1101/gps_trajectories/000_20081023025304_000_unlabeled.csv")
df_trayectoria_2 = pd.read_csv("data/datos_ET_TLY1101/gps_trajectories/002_20081201000933_000_unlabeled.csv")

print(df_trayectoria_1.head())
#½½
print(df_trayectoria_2.head())
# Se observa que los datasets contienen la misma estructura de columnas.
# Procederemos a unificar todos los archivos de trayectorias en un solo DataFrame.

# %% [markdown]
# ## Unificación de todos los datasets
# Creamos un DataFrame resumen con una fila por trayectoria (un archivo CSV).

# %%
from pathlib import Path

ruta_trayectorias = Path("data/datos_ET_TLY1101/gps_trajectories")
registros = []

for archivo in sorted(ruta_trayectorias.glob("*.csv")):
    df = pd.read_csv(archivo)
    if df.empty:
        continue

    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime")

    registros.append(
        {
            "ID": archivo.stem,
            "Latitud inicial": df["lat"].iloc[0],
            "Latitud final": df["lat"].iloc[-1],
            "Longitud inicial": df["lon"].iloc[0],
            "Longitud final": df["lon"].iloc[-1],
            "Fecha inicial": df["datetime"].iloc[0],
        }
    )

df_trayectorias = pd.DataFrame(registros)

# Orden descendente: de la fecha más nueva a la más vieja
df_trayectorias = df_trayectorias.sort_values("Fecha inicial", ascending=False).reset_index(drop=True)

print(df_trayectorias.head())
