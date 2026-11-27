import io
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# =========================================================
# CONFIGURACION GENERAL
# =========================================================

st.set_page_config(
    page_title="Análisis de Homicidios | Analítica de Datos",
    page_icon="📊",
    layout="wide",
)

sns.set_theme(style="whitegrid")

st.markdown(
    """
<style>
    .block-container { padding-top: 2rem; }
    div[data-testid="stMetric"] {
        background: #111111;
        border: 1px solid #333333;
        padding: 18px;
        border-radius: 12px;
    }
    div[data-testid="stMetric"] *,
    div[data-testid="stMetricLabel"] *,
    div[data-testid="stMetricValue"] * {
        color: #ffffff !important;
    }
    h1, h2, h3 { color: #f8fafc; }
</style>
""",
    unsafe_allow_html=True,
)

NOMBRE_CSV = "Homicide_Reports_1980_2014.csv"

MESES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MES_NUM = {mes: i + 1 for i, mes in enumerate(MESES)}

BINS_EDAD = [-1, 12, 18, 30, 50, 100]
ETIQUETAS_EDAD = ["Niñez", "Adolescencia", "Juventud", "Adultez", "Adulto mayor"]


# =========================================================
# CARGA DE DATOS
# =========================================================

def localizar_csv():
    """Busca el CSV junto a app.py, en data/ o en la carpeta superior."""
    base = Path(__file__).resolve().parent
    nombre = NOMBRE_CSV.lower().replace(".csv", "")

    def coincide(ruta):
        # Acepta variantes como "Homicide_Reports_1980_2014 (1).csv"
        return ruta.suffix.lower() == ".csv" and ruta.stem.lower().startswith(nombre)

    # 1) Carpeta de app.py y todas sus subcarpetas
    for ruta in base.rglob("*.csv"):
        if coincide(ruta):
            return ruta

    # 2) Carpeta superior y sus subcarpetas directas
    for patron in ("*.csv", "*/*.csv", "*/*/*.csv"):
        for ruta in base.parent.glob(patron):
            if coincide(ruta):
                return ruta

    return None


@st.cache_data(show_spinner="Cargando dataset...")
def cargar_csv(ruta):
    return pd.read_csv(ruta, low_memory=False)


@st.cache_data(show_spinner="Limpiando datos...")
def limpiar_datos(_df, clave):
    """Misma limpieza del notebook. `clave` solo sirve para el caché."""
    d = _df.drop_duplicates().copy()

    # Edades: los valores desconocidos vienen codificados, no como nulos
    d["Perpetrator Age"] = pd.to_numeric(d["Perpetrator Age"], errors="coerce")
    d.loc[d["Perpetrator Age"] == 0, "Perpetrator Age"] = np.nan

    d["Victim Age"] = pd.to_numeric(d["Victim Age"], errors="coerce")
    d.loc[d["Victim Age"] > 100, "Victim Age"] = np.nan

    # Variables nuevas
    d["Mes_Num"] = d["Month"].map(MES_NUM)
    d["Grupo_Edad_Victima"] = pd.cut(
        d["Victim Age"], bins=BINS_EDAD, labels=ETIQUETAS_EDAD
    )
    d["Grupo_Edad_Perpetrador"] = pd.cut(
        d["Perpetrator Age"], bins=BINS_EDAD, labels=ETIQUETAS_EDAD
    )
    d["Resuelto"] = (d["Crime Solved"] == "Yes").astype(int)

    return d


ruta_csv = localizar_csv()

if ruta_csv is not None:
    datos_originales = cargar_csv(ruta_csv)
else:
    st.warning(
        f"No se encontró **{NOMBRE_CSV}** junto a app.py ni en la carpeta data/. "
        "Sube el archivo para continuar."
    )
    archivo = st.file_uploader("Sube el CSV de homicidios", type="csv")
    if archivo is None:
        st.stop()
    datos_originales = pd.read_csv(archivo, low_memory=False)

datos = limpiar_datos(datos_originales, clave=len(datos_originales))


# =========================================================
# MODELO PREDICTIVO (¿se resuelve el caso?)
# =========================================================

VARS_NUM = ["Year", "Mes_Num", "Victim Age"]
VARS_CAT = ["State", "Agency Type", "Victim Sex", "Victim Race", "Weapon"]
VARIABLES = VARS_NUM + VARS_CAT


@st.cache_resource(show_spinner="Entrenando modelo (solo la primera vez)...")
def entrenar_modelo(_datos, clave):
    # Muestra para que el entrenamiento sea rápido
    muestra = _datos.sample(n=min(100_000, len(_datos)), random_state=42)

    X = muestra[VARIABLES]
    y = muestra["Resuelto"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    transformador = ColumnTransformer(
        transformers=[
            ("numericas", SimpleImputer(strategy="median"), VARS_NUM),
            (
                "categoricas",
                Pipeline(
                    [
                        ("imputador", SimpleImputer(strategy="most_frequent")),
                        ("codificador", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                VARS_CAT,
            ),
        ]
    )

    modelo = Pipeline(
        [
            ("preprocesamiento", transformador),
            (
                "clasificador",
                RandomForestClassifier(
                    n_estimators=80,
                    max_depth=12,
                    min_samples_leaf=5,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    modelo.fit(X_train, y_train)
    predicciones = modelo.predict(X_test)

    metricas = {
        "accuracy": accuracy_score(y_test, predicciones),
        "precision": precision_score(y_test, predicciones),
        "recall": recall_score(y_test, predicciones),
        "f1": f1_score(y_test, predicciones),
        "matriz": confusion_matrix(y_test, predicciones),
        "base": max(y_test.mean(), 1 - y_test.mean()),
    }

    # Importancia de variables sobre una submuestra de prueba
    sub = X_test.sample(n=min(3000, len(X_test)), random_state=42)
    imp = permutation_importance(
        modelo, sub, y_test.loc[sub.index], n_repeats=3, random_state=42, n_jobs=-1
    )
    importancia = (
        pd.DataFrame({"Variable": X_test.columns, "Importancia": imp.importances_mean})
        .sort_values("Importancia", ascending=False)
        .reset_index(drop=True)
    )

    return modelo, metricas, importancia


# =========================================================
# FUNCIONES AUXILIARES
# =========================================================

def mostrar_titulo(titulo, descripcion):
    st.title(titulo)
    st.write(descripcion)
    st.divider()


def mostrar(fig):
    st.pyplot(fig)
    plt.close(fig)


# =========================================================
# MENU LATERAL
# =========================================================

st.sidebar.title("📊 Analítica de Datos")
st.sidebar.write("Análisis exploratorio de homicidios en EE.UU. (1980-2014).")

opcion = st.sidebar.radio(
    "Navegación",
    [
        "Inicio",
        "Limpieza de datos",
        "Análisis exploratorio",
        "Visualizaciones",
        "Modelo predictivo",
        "Realizar predicción",
        "Conclusiones",
        "Exportar resultados",
    ],
)

st.sidebar.divider()
st.sidebar.caption(
    "Sara Margarita Gonzalez Burgos\n\nEimmy Edith Ramirez Fernandez\n\n"
    "Proyecto académico | Analítica de Datos"
)


# =========================================================
# 1. INICIO
# =========================================================

if opcion == "Inicio":

    st.title("Análisis de Homicidios en EE.UU.")
    st.subheader("Homicide Reports 1980-2014")

    st.write(
        """
    Esta aplicación presenta el proceso completo de Analítica de Datos:
    exploración, limpieza, transformación, visualización y un modelo
    predictivo sobre el conjunto de datos de homicidios.
    """
    )
    st.divider()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Registros", f"{len(datos):,}")
    col2.metric("Periodo", f"{datos['Year'].min()} - {datos['Year'].max()}")
    col3.metric("Casos resueltos", f"{datos['Resuelto'].mean() * 100:.1f}%")
    col4.metric("Edad promedio víctima", f"{datos['Victim Age'].mean():.1f}")

    st.subheader("Resumen del conjunto de datos")

    col1, col2 = st.columns(2)
    with col1:
        st.write("**Primeros registros**")
        st.dataframe(datos.head(10), width="stretch")
    with col2:
        st.write("**Información estadística**")
        st.dataframe(
            datos[["Year", "Victim Age", "Perpetrator Age"]].describe().round(2),
            width="stretch",
        )

    st.info("Usa el menú lateral para recorrer cada etapa del análisis.")


# =========================================================
# 2. LIMPIEZA
# =========================================================

elif opcion == "Limpieza de datos":

    mostrar_titulo(
        "Limpieza de datos",
        "Identificación y tratamiento de valores nulos, duplicados y desconocidos.",
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Registros originales", f"{len(datos_originales):,}")
    col2.metric("Registros tras limpieza", f"{len(datos):,}")
    col3.metric("Duplicados eliminados", f"{len(datos_originales) - len(datos):,}")

    st.write(
        f"Valores nulos en el dataset original: "
        f"**{int(datos_originales.isnull().sum().sum())}**"
    )

    st.subheader("Valores desconocidos codificados")
    st.write(
        "El dataset no tiene nulos, pero los desconocidos vienen codificados: "
        "edad 0 en el perpetrador, edades mayores a 100 en la víctima y "
        "la palabra *Unknown* en variables categóricas."
    )

    desconocidos = pd.DataFrame(
        {
            "Variable": [
                "Perpetrator Age",
                "Victim Age",
                "Weapon",
                "Relationship",
                "Perpetrator Sex",
                "Perpetrator Race",
            ],
            "Desconocidos": [
                int(datos["Perpetrator Age"].isna().sum()),
                int(datos["Victim Age"].isna().sum()),
                int((datos["Weapon"] == "Unknown").sum()),
                int((datos["Relationship"] == "Unknown").sum()),
                int((datos["Perpetrator Sex"] == "Unknown").sum()),
                int((datos["Perpetrator Race"] == "Unknown").sum()),
            ],
        }
    )
    desconocidos["Porcentaje"] = (
        desconocidos["Desconocidos"] / len(datos) * 100
    ).round(1)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.dataframe(desconocidos, width="stretch")
    with col2:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=desconocidos, x="Porcentaje", y="Variable", ax=ax)
        ax.set_title("Porcentaje de valores desconocidos")
        ax.set_xlabel("%")
        mostrar(fig)

    st.subheader("Efecto de la limpieza en la edad del perpetrador")
    media_antes = pd.to_numeric(
        datos_originales["Perpetrator Age"], errors="coerce"
    ).mean()
    media_despues = datos["Perpetrator Age"].mean()

    col1, col2 = st.columns(2)
    col1.metric("Edad promedio ANTES (con ceros)", f"{media_antes:.1f}")
    col2.metric("Edad promedio DESPUÉS", f"{media_despues:.1f}")

    st.subheader("Valores atípicos (edad de la víctima, método IQR)")
    q1 = datos["Victim Age"].quantile(0.25)
    q3 = datos["Victim Age"].quantile(0.75)
    iqr = q3 - q1
    limite_inf = q1 - 1.5 * iqr
    limite_sup = q3 + 1.5 * iqr
    n_outliers = int(
        ((datos["Victim Age"] < limite_inf) | (datos["Victim Age"] > limite_sup)).sum()
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Límite inferior", f"{limite_inf:.0f}")
    col2.metric("Límite superior", f"{limite_sup:.0f}")
    col3.metric("Outliers", f"{n_outliers:,}")

    st.success(
        "Los outliers son víctimas de edad avanzada: casos reales poco "
        "frecuentes, por eso se conservaron en el dataset."
    )

    st.subheader("Tipos de datos")
    tipos = pd.DataFrame(
        {
            "Variable": datos.dtypes.index,
            "Tipo de dato": datos.dtypes.astype(str).values,
        }
    )
    st.dataframe(tipos, width="stretch")


# =========================================================
# 3. ANALISIS EXPLORATORIO
# =========================================================

elif opcion == "Análisis exploratorio":

    mostrar_titulo(
        "Análisis exploratorio de datos",
        "Exploración estadística de las víctimas, los perpetradores y los casos.",
    )

    st.subheader("Estadísticas descriptivas")
    st.dataframe(
        datos[
            ["Year", "Victim Age", "Perpetrator Age", "Victim Count", "Perpetrator Count"]
        ]
        .describe()
        .round(2),
        width="stretch",
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Distribución de edad de las víctimas")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(datos["Victim Age"].dropna(), bins=30, kde=True, ax=ax)
        ax.set_xlabel("Edad")
        ax.set_ylabel("Cantidad de víctimas")
        mostrar(fig)

    with col2:
        st.subheader("Boxplot de edad de las víctimas")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(x=datos["Victim Age"].dropna(), ax=ax)
        ax.set_xlabel("Edad")
        mostrar(fig)

    st.subheader("Matriz de correlación")
    numericas = datos[
        ["Year", "Victim Age", "Perpetrator Age", "Victim Count", "Perpetrator Count"]
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(numericas.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title("Correlación entre variables numéricas")
    mostrar(fig)

    st.subheader("Grupos de edad")
    grupos = pd.DataFrame(
        {
            "Víctima": datos["Grupo_Edad_Victima"].value_counts().reindex(ETIQUETAS_EDAD),
            "Perpetrador": datos["Grupo_Edad_Perpetrador"]
            .value_counts()
            .reindex(ETIQUETAS_EDAD),
        }
    )
    st.dataframe(grupos, width="stretch")


# =========================================================
# 4. VISUALIZACIONES
# =========================================================

elif opcion == "Visualizaciones":

    mostrar_titulo(
        "Visualización de datos",
        "Representación gráfica de los principales indicadores. "
        "Usa los filtros para explorar.",
    )

    col1, col2 = st.columns([1, 2])
    anios = col1.slider(
        "Rango de años",
        int(datos["Year"].min()),
        int(datos["Year"].max()),
        (int(datos["Year"].min()), int(datos["Year"].max())),
    )
    estados = col2.multiselect("Estados", sorted(datos["State"].unique()))

    f = datos[datos["Year"].between(*anios)]
    if estados:
        f = f[f["State"].isin(estados)]

    if f.empty:
        st.warning("No hay datos con los filtros seleccionados.")
        st.stop()

    st.caption(f"{len(f):,} registros con los filtros actuales.")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Tiempo", "Armas y relación", "Víctima y perpetrador", "Geografía"]
    )

    # ---------------- TIEMPO ----------------
    with tab1:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Homicidios por año")
            por_anio = f.groupby("Year").size()
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(por_anio.index, por_anio.values, marker="o")
            ax.set_xlabel("Año")
            ax.set_ylabel("Cantidad de homicidios")
            mostrar(fig)

        with col2:
            st.subheader("Homicidios por mes")
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.countplot(x="Month", data=f, order=MESES, ax=ax)
            ax.tick_params(axis="x", rotation=45)
            ax.set_xlabel("Mes")
            ax.set_ylabel("Cantidad")
            mostrar(fig)

    # ---------------- ARMAS Y RELACION ----------------
    with tab2:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Tipo de arma")
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.countplot(
                y="Weapon", data=f, order=f["Weapon"].value_counts().index, ax=ax
            )
            ax.set_xlabel("Cantidad")
            ax.set_ylabel("Arma")
            mostrar(fig)

        with col2:
            st.subheader("Relación víctima-perpetrador (sin Unknown)")
            rel = f[f["Relationship"] != "Unknown"]["Relationship"].value_counts().head(10)
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.barplot(x=rel.values, y=rel.index, ax=ax)
            ax.set_xlabel("Cantidad")
            ax.set_ylabel("Relación")
            mostrar(fig)

        st.subheader("Casos resueltos vs no resueltos")
        col1, col2 = st.columns([1, 2])
        with col1:
            st.dataframe(
                (f["Crime Solved"].value_counts(normalize=True) * 100)
                .round(1)
                .rename("%"),
                width="stretch",
            )
        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.countplot(x="Crime Solved", data=f, ax=ax)
            ax.set_xlabel("¿Resuelto?")
            ax.set_ylabel("Cantidad")
            mostrar(fig)

    # ---------------- VICTIMA Y PERPETRADOR ----------------
    with tab3:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Grupos de edad")
            comp = pd.DataFrame(
                {
                    "Víctima": f["Grupo_Edad_Victima"]
                    .value_counts()
                    .reindex(ETIQUETAS_EDAD),
                    "Perpetrador": f["Grupo_Edad_Perpetrador"]
                    .value_counts()
                    .reindex(ETIQUETAS_EDAD),
                }
            )
            fig, ax = plt.subplots(figsize=(8, 5))
            comp.plot(kind="bar", ax=ax)
            ax.tick_params(axis="x", rotation=0)
            ax.set_xlabel("Grupo de edad")
            ax.set_ylabel("Cantidad")
            mostrar(fig)

        with col2:
            st.subheader("Sexo")
            sexo = pd.DataFrame(
                {
                    "Víctima": f["Victim Sex"].value_counts(),
                    "Perpetrador": f["Perpetrator Sex"].value_counts(),
                }
            ).fillna(0)
            fig, ax = plt.subplots(figsize=(8, 5))
            sexo.plot(kind="bar", ax=ax)
            ax.tick_params(axis="x", rotation=0)
            ax.set_xlabel("Sexo")
            ax.set_ylabel("Cantidad")
            mostrar(fig)

        st.subheader("Distribución de edad de las víctimas")
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.histplot(f["Victim Age"].dropna(), bins=30, kde=True, ax=ax)
        ax.set_xlabel("Edad")
        mostrar(fig)

    # ---------------- GEOGRAFIA ----------------
    with tab4:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Top 10 estados")
            top_estados = f["State"].value_counts().head(10)
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.barplot(x=top_estados.values, y=top_estados.index, ax=ax)
            ax.set_xlabel("Cantidad")
            ax.set_ylabel("Estado")
            mostrar(fig)

        with col2:
            st.subheader("Top 20 ciudades / condados")
            top_ciudades = f.groupby(["City", "State"]).size().nlargest(20)
            etiquetas = [f"{c}, {s}" for c, s in top_ciudades.index]
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.barplot(x=top_ciudades.values, y=etiquetas, ax=ax)
            ax.set_xlabel("Cantidad de incidentes")
            ax.set_ylabel("")
            mostrar(fig)


# =========================================================
# 5. MODELO PREDICTIVO
# =========================================================

elif opcion == "Modelo predictivo":

    mostrar_titulo(
        "Modelo predictivo",
        "Random Forest que estima si un homicidio será resuelto.",
    )

    modelo, metricas, importancia = entrenar_modelo(datos, clave=len(datos))

    st.subheader("Configuración del modelo")
    st.write(
        """
    **Algoritmo:** Random Forest Classifier (80 árboles)

    **Variable objetivo:** `Crime Solved` (resuelto = 1, no resuelto = 0)

    **Variables predictoras:** año, mes, edad de la víctima, estado, tipo de agencia,
    sexo de la víctima, raza de la víctima y arma.

    **División de datos:** 80% entrenamiento y 20% prueba, sobre una muestra de
    100,000 registros.

    Las variables del perpetrador **no se usan**, porque un caso sin perpetrador
    identificado casi siempre es un caso sin resolver y eso falsearía el modelo.
    """
    )

    st.subheader("Resultados de evaluación")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Exactitud", f"{metricas['accuracy'] * 100:.1f}%")
    col2.metric("Precisión", f"{metricas['precision'] * 100:.1f}%")
    col3.metric("Recall", f"{metricas['recall'] * 100:.1f}%")
    col4.metric("F1", f"{metricas['f1']:.3f}")

    st.write("### Interpretación de las métricas")
    st.write(
        f"""
    - **Exactitud:** el modelo acierta en {metricas['accuracy'] * 100:.1f}% de los casos
      de prueba. Si siempre dijera la clase más común acertaría
      {metricas['base'] * 100:.1f}%, que es la referencia para comparar.
    - **Precisión:** cuando predice "resuelto", acierta {metricas['precision'] * 100:.1f}%.
    - **Recall:** detecta {metricas['recall'] * 100:.1f}% de los casos que realmente
      se resolvieron.
    - **F1:** equilibrio entre precisión y recall.
    """
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Matriz de confusión")
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            metricas["matriz"],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["No resuelto", "Resuelto"],
            yticklabels=["No resuelto", "Resuelto"],
            ax=ax,
        )
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")
        mostrar(fig)

    with col2:
        st.subheader("Importancia de las variables")
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.barplot(data=importancia, x="Importancia", y="Variable", ax=ax)
        mostrar(fig)

    st.dataframe(importancia, width="stretch")


# =========================================================
# 6. REALIZAR PREDICCION
# =========================================================

elif opcion == "Realizar predicción":

    mostrar_titulo(
        "Predicción de resolución de un caso",
        "Introduce las características del caso para estimar la probabilidad "
        "de que sea resuelto.",
    )

    modelo, metricas, importancia = entrenar_modelo(datos, clave=len(datos))

    with st.form("formulario_prediccion"):
        col1, col2 = st.columns(2)

        with col1:
            estado = st.selectbox("Estado", sorted(datos["State"].unique()))
            agencia = st.selectbox(
                "Tipo de agencia", sorted(datos["Agency Type"].unique())
            )
            arma = st.selectbox("Arma", sorted(datos["Weapon"].unique()))
            anio = st.slider("Año", 1980, 2014, 2000)

        with col2:
            sexo_v = st.selectbox(
                "Sexo de la víctima", sorted(datos["Victim Sex"].unique())
            )
            raza_v = st.selectbox(
                "Raza de la víctima", sorted(datos["Victim Race"].unique())
            )
            edad_v = st.slider("Edad de la víctima", 0, 100, 30)
            mes = st.selectbox("Mes", MESES)

        enviar = st.form_submit_button("Generar predicción", width="stretch")

    if enviar:
        nuevo = pd.DataFrame(
            [
                {
                    "Year": anio,
                    "Mes_Num": MES_NUM[mes],
                    "Victim Age": edad_v,
                    "State": estado,
                    "Agency Type": agencia,
                    "Victim Sex": sexo_v,
                    "Victim Race": raza_v,
                    "Weapon": arma,
                }
            ]
        )

        prob = float(modelo.predict_proba(nuevo)[0, 1])

        st.divider()
        st.success("Predicción generada correctamente.")

        col1, col2 = st.columns(2)
        col1.metric("Probabilidad de que se resuelva", f"{prob * 100:.1f}%")
        col2.metric(
            "Predicción", "Resuelto" if prob >= 0.5 else "No resuelto"
        )
        st.progress(prob)

        st.write("### Datos utilizados")
        st.dataframe(nuevo, width="stretch")

        st.caption(
            "Es una estimación estadística basada en datos históricos y no "
            "representa una garantía sobre ningún caso real."
        )


# =========================================================
# 7. CONCLUSIONES
# =========================================================

elif opcion == "Conclusiones":

    mostrar_titulo(
        "Conclusiones",
        "Principales hallazgos del análisis exploratorio.",
    )

    st.markdown(
        """
1. **Calidad de datos:** 638,454 registros sin nulos ni duplicados, pero con
   desconocidos codificados (edad 0 en el perpetrador, edades > 100 en la víctima).
   Al corregirlos, la edad promedio del perpetrador pasó de 20.3 a 30.7 años.

2. **Víctimas:** la edad típica es de 30 años y casi el 73% son jóvenes o adultos.
   Aprox. 77% son hombres.

3. **Perpetradores:** predominan jóvenes y adultos, y aprox. 89% son hombres
   (entre los casos conocidos).

4. **Outliers:** 25,755 víctimas de edad avanzada (aprox. 4%). Son casos reales,
   por eso se conservaron.

5. **Tendencia:** el punto más alto fue en 1993 (aprox. 24,300 casos) y la
   tendencia general baja hasta 2014 (aprox. 14,300).

6. **Armas:** las armas de fuego son aprox. 66% de los casos; Handgun es la
   más usada (317,484).

7. **Relación:** conocidos y desconocidos son los casos más comunes, pero el
   42.8% de los registros es "Unknown".

8. **Casos resueltos:** 70.2% resueltos y 29.8% sin resolver.

9. **Geografía y meses:** California, Texas y Nueva York lideran en homicidios;
   julio y agosto son los meses con más casos.

10. **Limitación:** el alto porcentaje de datos desconocidos reduce la precisión
    de las conclusiones sobre los perpetradores.
"""
    )


# =========================================================
# 8. EXPORTACION
# =========================================================

elif opcion == "Exportar resultados":

    mostrar_titulo(
        "Exportación de resultados",
        "Descarga los datos limpios, las métricas y el modelo entrenado.",
    )

    st.subheader("Datos limpios")
    st.dataframe(datos.head(10), width="stretch")

    if st.checkbox("Preparar CSV completo (tarda unos segundos)"):
        st.download_button(
            label="📥 Descargar datos limpios CSV",
            data=datos.to_csv(index=False).encode("utf-8"),
            file_name="Homicide_Reports_1980_2014_limpio.csv",
            mime="text/csv",
        )

    st.divider()

    st.subheader("Resultados del modelo")
    modelo, metricas, importancia = entrenar_modelo(datos, clave=len(datos))

    resultados = pd.DataFrame(
        {
            "Métrica": ["Exactitud", "Precisión", "Recall", "F1"],
            "Valor": [
                metricas["accuracy"],
                metricas["precision"],
                metricas["recall"],
                metricas["f1"],
            ],
        }
    )
    st.dataframe(resultados, width="stretch")

    st.download_button(
        label="📥 Descargar métricas CSV",
        data=resultados.to_csv(index=False).encode("utf-8"),
        file_name="metricas_modelo.csv",
        mime="text/csv",
    )

    st.divider()

    st.subheader("Guardar modelo entrenado")
    if st.checkbox("Preparar archivo del modelo"):
        buffer = io.BytesIO()
        joblib.dump(modelo, buffer, compress=3)
        st.download_button(
            label="📥 Descargar modelo entrenado",
            data=buffer.getvalue(),
            file_name="modelo_resolucion_casos.pkl",
            mime="application/octet-stream",
        )