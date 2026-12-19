# %% [markdown]
# # Evaluación Final Transversal: Caso TransDragón
# En esta primera parte cargamos las librerías y probamos el entorno.

# %% [markdown]
# ## Análisis inicial de los datos
# Procedemos a visualizar algunos datasets de trayectorias.

# %%
import pandas as pd
import numpy as np

# Inicialización de variables (rutas de ejemplo)
df_trayectoria_1 = pd.read_csv("data/datos_ET_TLY1101/gps_trajectories/000_20081023025304_000_unlabeled.csv")
df_trayectoria_2 = pd.read_csv("data/datos_ET_TLY1101/gps_trajectories/002_20081201000933_000_unlabeled.csv")

# %%
# Vista rápida del primer dataset
df_trayectoria_1.head()

# %%
# Vista rápida del segundo dataset
df_trayectoria_2.head()

# %% [markdown]
# Se observa que los datasets contienen la misma estructura de columnas.
# Procederemos a unificar todos los archivos de trayectorias en un solo DataFrame.

# %% [markdown]
# ## Unificación de todos los datasets
# Creamos un DataFrame resumen con una fila por trayectoria (un archivo CSV).
# Para evitar reprocesar los 32.009 archivos cada vez, guardamos una copia en `data/`.

# %%
from pathlib import Path


def haversine_km(lat1, lon1, lat2, lon2):
    """Distancia Haversine en kilómetros (vectores numpy/pandas)."""
    r = 6371.0
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def normalizar_etiqueta(label):
    """Normaliza etiquetas según el enunciado."""
    if pd.isna(label) or str(label).strip() == "":
        return "unlabeled"
    label = str(label).strip().lower()
    if label == "taxi":
        return "car"
    if label in {"light rail", "subway"}:
        return "train"
    return label


ruta_trayectorias = Path("data/datos_ET_TLY1101/gps_trajectories")
ruta_salida = Path("data/trayectorias_resumen.csv")

columnas_resumen = [
    "ID",
    "Usuario",
    "Latitud inicial",
    "Latitud final",
    "Longitud inicial",
    "Longitud final",
    "Fecha inicial",
    "Duración (s)",
    "N",
    "Etiqueta",
    "Distancia total (km)",
    "Distancia inicio-fin (km)",
]

if ruta_salida.exists():
    # Cargar copia ya procesada (más rápido y sin reprocesar CSVs)
    df_trayectorias = pd.read_csv(ruta_salida, parse_dates=["Fecha inicial"])
else:
    registros = []
    for archivo in sorted(ruta_trayectorias.glob("*.csv")):
        # Leemos solo columnas necesarias para reducir uso de memoria
        df = pd.read_csv(archivo, usecols=["lat", "lon", "datetime", "label"])
        if df.empty:
            continue

        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.sort_values("datetime").reset_index(drop=True)

        # Etiqueta de la trayectoria (modo más frecuente)
        etiqueta = normalizar_etiqueta(df["label"].dropna().mode().iloc[0] if not df["label"].dropna().mode().empty else "unlabeled")

        # Duración total en segundos
        duracion_s = (df["datetime"].iloc[-1] - df["datetime"].iloc[0]).total_seconds()

        # Distancia total recorrida (suma de tramos consecutivos)
        dist_total_km = haversine_km(
            df["lat"].iloc[:-1].to_numpy(),
            df["lon"].iloc[:-1].to_numpy(),
            df["lat"].iloc[1:].to_numpy(),
            df["lon"].iloc[1:].to_numpy(),
        ).sum()

        # Distancia en línea recta entre inicio y fin
        dist_recta_km = haversine_km(
            df["lat"].iloc[0], df["lon"].iloc[0], df["lat"].iloc[-1], df["lon"].iloc[-1]
        )

        registros.append(
            {
                "ID": archivo.stem,  # ID de la trayectoria (nombre del archivo)
                "Usuario": archivo.name.split("_")[0],  # ID de usuario (prefijo del archivo)
                "Latitud inicial": df["lat"].iloc[0],
                "Latitud final": df["lat"].iloc[-1],
                "Longitud inicial": df["lon"].iloc[0],
                "Longitud final": df["lon"].iloc[-1],
                "Fecha inicial": df["datetime"].iloc[0],
                "Duración (s)": duracion_s,
                "N": len(df),
                "Etiqueta": etiqueta,
                "Distancia total (km)": float(dist_total_km),
                "Distancia inicio-fin (km)": float(dist_recta_km),
            }
        )

    df_trayectorias = pd.DataFrame(registros, columns=columnas_resumen)

    # Orden descendente: de la fecha más nueva a la más vieja
    df_trayectorias = df_trayectorias.sort_values("Fecha inicial", ascending=False).reset_index(drop=True)

    # Guardar copia para futuras ejecuciones
    df_trayectorias.to_csv(ruta_salida, index=False)
    del registros

# %%
# Vista rápida del dataset unificado
df_trayectorias.head()

# %% [markdown]
# ## Preguntas de análisis exploratorio

# %% [markdown]
# ### (a) ¿Cuántas trayectorias en total tiene conjunto de datos?

# %%
total_trayectorias = len(df_trayectorias)
print(total_trayectorias)

# %% [markdown]
# El conjunto de datos unificado contiene **32.009 trayectorias** en total (una fila por archivo CSV/trajectory).

# %% [markdown]
# ### (b) ¿Cuántas trayectorias hay por cada modo de transporte?

# %%
trayectorias_por_modo = df_trayectorias["Etiqueta"].value_counts().rename_axis("Modo de transporte").reset_index(name="Cantidad de trayectorias")
trayectorias_por_modo

# %% [markdown]
# La tabla anterior muestra la cantidad de trayectorias por modo de transporte. Se observa que la mayoría está `unlabeled` (sin etiqueta), y entre las etiquetadas predominan modos como `walk`, `bus` y `bike`. (Las etiquetas `taxi` se consideran `car` y `subway/light rail` se consideran `train`, según el enunciado).

# %% [markdown]
# ### (c) ¿Cuántas trayectorias no están etiquetadas?

# %%
trayectorias_no_etiquetadas = (df_trayectorias["Etiqueta"] == "unlabeled").sum()
trayectorias_etiquetadas = (df_trayectorias["Etiqueta"] != "unlabeled").sum()
print("No etiquetadas:", trayectorias_no_etiquetadas)
print("Etiquetadas:", trayectorias_etiquetadas)

# %% [markdown]
# Hay **22.271 trayectorias no etiquetadas** (`unlabeled`) y **9.738 etiquetadas**. Esto implica que una parte importante del dataset no tiene modo de transporte identificado.

# %% [markdown]
# ### (d) ¿En qué región geográfica se producen los viajes?

# %%
resumen_region = {
    "lat_min": df_trayectorias[["Latitud inicial", "Latitud final"]].min().min(),
    "lat_max": df_trayectorias[["Latitud inicial", "Latitud final"]].max().max(),
    "lon_min": df_trayectorias[["Longitud inicial", "Longitud final"]].min().min(),
    "lon_max": df_trayectorias[["Longitud inicial", "Longitud final"]].max().max(),
}
print(resumen_region)

# %% [markdown]
# Las coordenadas cubren principalmente la región de **Beijing (Pekín), China** y sus alrededores (latitudes alrededor de ~39-40 y longitudes alrededor de ~116), lo cual coincide con el origen del dataset Geolife. También pueden existir algunos puntos extremos/outliers.

# %% [markdown]
# ### (e) ¿Cómo se distribuyen los tiempos de viaje de las trayectorias según el modo de transporte?

# %%
distribucion_duracion = (
    df_trayectorias.assign(**{"Duración (min)": df_trayectorias["Duración (s)"] / 60})
    .groupby("Etiqueta")["Duración (min)"]
    .agg(["count", "mean", "median", "min", "max"])
    .sort_values("count", ascending=False)
)
print(distribucion_duracion)

# %%
import matplotlib.pyplot as plt

df_plot = df_trayectorias.copy()
df_plot["Duración (min)"] = df_plot["Duración (s)"] / 60

# Filtrar valores extremos para visualizar mejor (percentil 99)
limite = df_plot["Duración (min)"].quantile(0.99)
df_plot_f = df_plot[df_plot["Duración (min)"] <= limite]

orden = df_plot_f["Etiqueta"].value_counts().index
datos_box = [df_plot_f.loc[df_plot_f["Etiqueta"] == m, "Duración (min)"].dropna() for m in orden]

plt.figure(figsize=(12, 5))
plt.boxplot(datos_box, tick_labels=orden, showfliers=False)
plt.xticks(rotation=45, ha="right")
plt.ylabel("Duración (min)")
plt.title("Distribución de duración de trayectorias por modo de transporte (sin outliers extremos)")
plt.tight_layout()
plt.show()

# %% [markdown]
# La tabla y el boxplot muestran que la duración varía según el modo de transporte. Por ejemplo, modos motorizados (como `car`, `bus`, `train`) suelen presentar trayectos más largos que `walk` en muchos casos, aunque hay alta variabilidad y valores atípicos. Se excluyeron outliers extremos (p99) en el gráfico para facilitar la lectura.

# %% [markdown]
# ### (f) ¿Cómo se distribuyen las distancias de las trayectorias según el modo de transporte?

# %%
distribucion_distancia = (
    df_trayectorias.groupby("Etiqueta")["Distancia total (km)"]
    .agg(["count", "mean", "median", "min", "max"])
    .sort_values("count", ascending=False)
)
print(distribucion_distancia)

# %%
df_plot = df_trayectorias.copy()
limite_km = df_plot["Distancia total (km)"].quantile(0.99)
df_plot_f = df_plot[df_plot["Distancia total (km)"] <= limite_km]

orden = df_plot_f["Etiqueta"].value_counts().index
datos_box = [df_plot_f.loc[df_plot_f["Etiqueta"] == m, "Distancia total (km)"].dropna() for m in orden]

plt.figure(figsize=(12, 5))
plt.boxplot(datos_box, tick_labels=orden, showfliers=False)
plt.xticks(rotation=45, ha="right")
plt.ylabel("Distancia total (km)")
plt.title("Distribución de distancia total por modo de transporte (sin outliers extremos)")
plt.tight_layout()
plt.show()

# %% [markdown]
# Las distancias también cambian por modo de transporte. En general, trayectorias a pie (`walk`) tienden a ser más cortas, mientras que modos como `car`, `bus` o `train` pueden cubrir distancias mayores. La distribución presenta gran dispersión, por lo que se recomienda complementar con percentiles/medianas además de la media.

# %% [markdown]
# ### (g) Grafica varias trayectorias de cada modo de transporte ¿en qué se diferencian?

# %%
# Seleccionamos algunos archivos de ejemplo por modo (etiquetados)
modos = [m for m in df_trayectorias["Etiqueta"].unique() if m != "unlabeled"]
ejemplos = (
    df_trayectorias[df_trayectorias["Etiqueta"].isin(modos)]
    .groupby("Etiqueta")
    .head(3)  # hasta 3 trayectorias por modo
)

fig, axes = plt.subplots(len(modos), 1, figsize=(8, 3 * max(1, len(modos))), squeeze=False)
axes = axes.flatten()

for ax, modo in zip(axes, modos):
    subset = ejemplos[ejemplos["Etiqueta"] == modo]
    for _, row in subset.iterrows():
        archivo = ruta_trayectorias / f"{row['ID']}.csv"
        if not archivo.exists():
            continue
        df_t = pd.read_csv(archivo, usecols=["lat", "lon", "datetime"])
        df_t = df_t.sort_values("datetime")
        ax.plot(df_t["lon"], df_t["lat"], linewidth=1, alpha=0.8)
    ax.set_title(f"Modo: {modo} (ejemplos)")
    ax.set_xlabel("Longitud")
    ax.set_ylabel("Latitud")

# Ocultar ejes sobrantes si los hubiera
for ax in axes[len(modos):]:
    ax.axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# En los gráficos se observan diferencias cualitativas por modo:
# - `walk`: trayectorias cortas y con más irregularidad local.
# - `bike`: trayectorias de longitud media, generalmente continuas.
# - `bus/car`: recorridos más largos por calles/avenidas, con trayectorias más extendidas.
# - `train/subway`: trayectos más lineales y largos en algunos casos.
#
# La forma exacta depende de la muestra seleccionada, pero ayuda a visualizar patrones espaciales por modo.
