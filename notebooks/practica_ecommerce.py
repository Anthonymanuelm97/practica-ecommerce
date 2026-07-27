import pandas as pd

pd.options.future.infer_string = False

df = pd.read_csv("data/pedidos_ecommerce.csv")

# Exploracion inicial
print("Forma del dataset: ", df.shape)
print("\nPrimeras filas: ")
print(df.head())
print("\nTipos de datos:")
print(df.dtypes)

# Identificar nulos
print(df.isnull().sum())
print()
print((df.isnull().sum() / len(df) * 100).round(2))

# Limpieza de nulos
df["TiempoEntregaDias"] = df["TiempoEntregaDias"].fillna(
    df["TiempoEntregaDias"].median())

df["MetodoPago"] = df["MetodoPago"].fillna(df["MetodoPago"].mode()[0])

df = df.drop(columns=["ComentarioCliente"])

# Confirmacion limpieza de nulos
print(df.isnull().sum().sum())
print()
print("Forma actual del dataset: ", df.shape)

# Eliminar duplicados
print("Filas antes: ", len(df))
df = df.drop_duplicates()
print("Filas despues: ", len(df))

# Verificar tipos de datos

print("Tipo de datos antes del cambio: ", df.dtypes)
df["CategoriaProducto"] = df["CategoriaProducto"].astype("category")
print("Tipo de datos despues del cambio: ", df.dtypes)

# Feature Engineering
df["MontoTotal"] = (df["CantidadArticulos"] * df["PrecioUnitario"]).round(2)
print(df[["CantidadArticulos", "PrecioUnitario", "MontoTotal"]].head())

print(df["MontoTotal"].describe())
umbral = df["MontoTotal"].median()
df["PedidoGrande"] = (df["MontoTotal"] > umbral).astype(int)

print(df["PedidoGrande"].value_counts())

# Extraer texto con regex

df["Sector"] = df["DireccionEnvio"].str.extract(r',\s*(.+)$')

print(df["Sector"].value_counts())
print()
print(df[["DireccionEnvio", "Sector"]].head())

# Agrupar en Categorias

df["VelocidadEntrega"] = pd.cut(
    df["TiempoEntregaDias"],
    bins=[0, 3, 7, float("inf")],
    labels=["Rapida", "Normal", "Lenta"]
)

print(df[["TiempoEntregaDias", "VelocidadEntrega"]].head(10))
print()
print(df["VelocidadEntrega"].value_counts())

# Mediana vs promedio
df_original = pd.read_csv("data/pedidos_ecommerce.csv")

tiempos = df_original["TiempoEntregaDias"].dropna()

# Separacion entregas atipicas y normales

atipicos = tiempos[tiempos >= 20]
normales = tiempos[tiempos < 20]
print("Con atipicos -> Media: ", round(tiempos.mean(), 2),
      "| Mediana: ", tiempos.median())
print("Sin atipicos -> Media: ", round(normales.mean(), 2),
      "|Mediana: ", normales.median())

print("="*50)
print("RESUMEN FINAL DEL DATASET")
print("="*50)
print(f"Filas: {df.shape[0]}")
print(f"Columnas: {df.shape[1]}")
print("\nColumnas nuevas creadas hoy:")
print([c for c in df.columns if c in ["MontoTotal",
      "PedidoGrande", "Sector", "VelocidadEntrega"]])
print(f"\nValores nulos restantes: {df.isnull().sum().sum()}")
print(df.head())
df.to_csv("data/pedidos_ecommerce_limpio.csv", index=False)
print("\n Archivo guardado como: data/pedidos_ecommerce_limpio.csv")
