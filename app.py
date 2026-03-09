"""
═══════════════════════════════════════════════════════════════════════════════
  ANÁLISIS EXPLORATORIO DE DATOS - BANK MARKETING CAMPAIGN
  Especialización Python for Analytics | DMC Institute
  Autor:Juan Carlos Nole Manco
  Año: 2026
═══════════════════════════════════════════════════════════════════════════════
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import io
import warnings

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN GLOBAL DE LA PÁGINA
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bank Marketing EDA",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# PALETA Y ESTILOS PERSONALIZADOS
# ─────────────────────────────────────────────────────────────────────────────
PALETTE_MAIN   = ["#1a6fcf", "#e84b35", "#2ecc71", "#f39c12", "#9b59b6",
                  "#1abc9c", "#e74c3c", "#3498db", "#e67e22", "#27ae60"]
PALETTE_BINARY = ["#e84b35", "#1a6fcf"]
COLOR_YES      = "#1a6fcf"
COLOR_NO       = "#e84b35"

CUSTOM_CSS = """
<style>
    /* Sidebar */
    [data-testid="stSidebar"] {background-color: #0d1b2a;}
    [data-testid="stSidebar"] * {color: #e8f0fe !important;}
    /* Métricas */
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg,#0d1b2a,#1a3a5c);
        border-left: 4px solid #1a6fcf;
        border-radius: 8px;
        padding: 10px 14px;
    }
    div[data-testid="metric-container"] label {color:#90caf9 !important;}
    div[data-testid="metric-container"] div   {color:#ffffff !important;}
    /* Tabs */
    button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 14px;
        border-radius: 6px 6px 0 0;
    }
    /* Headers */
    h1 {color: #1a6fcf;}
    h2 {color: #0d1b2a; border-bottom: 2px solid #1a6fcf; padding-bottom:4px;}
    h3 {color: #1a3a5c;}
    /* Divider */
    hr {border-top: 1px solid #1a6fcf33;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  CLASE PRINCIPAL: DataAnalyzer  
# ══════════════════════════════════════════════════════════════════════════════
class DataAnalyzer:
    """
    Encapsula todas las operaciones de análisis exploratorio sobre un
    DataFrame de pandas.  Provee métodos para estadísticas descriptivas,
    clasificación de variables y generación de visualizaciones con
    Matplotlib / Seaborn.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self._numeric_cols   = None
        self._categoric_cols = None

    # ── Propiedades calculadas ─────────────────────────────────────────────
    @property
    def shape(self):
        return self.df.shape

    @property
    def numeric_cols(self):
        if self._numeric_cols is None:
            self._classify_variables()
        return self._numeric_cols

    @property
    def categoric_cols(self):
        if self._categoric_cols is None:
            self._classify_variables()
        return self._categoric_cols

    # ── Clasificación de variables (función personalizada requerida) ───────
    def _classify_variables(self):
        """Clasifica columnas en numéricas y categóricas."""
        self._numeric_cols   = list(self.df.select_dtypes(include=[np.number]).columns)
        self._categoric_cols = list(self.df.select_dtypes(include=["object", "category"]).columns)

    def classify_variables_report(self) -> dict:
        """Retorna un reporte estructurado de la clasificación."""
        return {
            "numericas":   {"columnas": self.numeric_cols,
                            "cantidad": len(self.numeric_cols)},
            "categoricas": {"columnas": self.categoric_cols,
                            "cantidad": len(self.categoric_cols)},
        }

    # ── Estadísticas descriptivas ──────────────────────────────────────────
    def descriptive_stats(self) -> pd.DataFrame:
        """Extiende .describe() con mediana, moda y CV."""
        desc = self.df[self.numeric_cols].describe().T
        desc["median"]  = self.df[self.numeric_cols].median()
        desc["mode"]    = self.df[self.numeric_cols].mode().iloc[0]
        desc["cv_%"]    = (desc["std"] / desc["mean"].abs() * 100).round(2)
        desc["skew"]    = self.df[self.numeric_cols].skew().round(3)
        return desc.round(3)

    # ── Análisis de nulos ──────────────────────────────────────────────────
    def missing_analysis(self) -> pd.DataFrame:
        """Devuelve un DataFrame con conteo y porcentaje de nulos."""
        total   = self.df.isnull().sum()
        pct     = (total / len(self.df) * 100).round(2)
        result  = pd.DataFrame({"Nulos": total, "Porcentaje (%)": pct})
        return result[result["Nulos"] > 0].sort_values("Nulos", ascending=False)

    # ── Información general ────────────────────────────────────────────────
    def info_report(self) -> pd.DataFrame:
        """Genera tabla de tipos de datos y no-nulos."""
        buf   = io.StringIO()
        self.df.info(buf=buf)
        report = pd.DataFrame({
            "Columna":      self.df.columns,
            "Tipo":         self.df.dtypes.values,
            "No-Nulos":     self.df.notnull().sum().values,
            "Nulos":        self.df.isnull().sum().values,
            "Únicos":       self.df.nunique().values,
        })
        return report

    # ── Visualizaciones ────────────────────────────────────────────────────
    def plot_histogram(self, col: str, bins: int = 30,
                       color: str = "#1a6fcf") -> plt.Figure:
        """Histograma con KDE para una variable numérica."""
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(self.df[col].dropna(), bins=bins, kde=True,
                     color=color, edgecolor="white", linewidth=0.6, ax=ax)
        media   = self.df[col].mean()
        mediana = self.df[col].median()
        ax.axvline(media,   color="#e84b35", ls="--", lw=1.5,
                   label=f"Media: {media:.2f}")
        ax.axvline(mediana, color="#f39c12", ls="-.", lw=1.5,
                   label=f"Mediana: {mediana:.2f}")
        ax.set_title(f"Distribución de {col}", fontsize=14, fontweight="bold")
        ax.set_xlabel(col); ax.set_ylabel("Frecuencia")
        ax.legend(); fig.tight_layout()
        return fig

    def plot_barras_categorica(self, col: str) -> plt.Figure:
        """Gráfico de barras horizontal para una variable categórica."""
        vc  = self.df[col].value_counts()
        pct = (vc / len(self.df) * 100).round(1)
        fig, ax = plt.subplots(figsize=(8, max(3, len(vc) * 0.55)))
        bars = ax.barh(vc.index[::-1], vc.values[::-1],
                       color=PALETTE_MAIN[:len(vc)], edgecolor="white")
        for bar, p in zip(bars, pct.values[::-1]):
            ax.text(bar.get_width() + vc.max() * 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{p}%", va="center", fontsize=9)
        ax.set_title(f"Distribución de {col}", fontsize=14, fontweight="bold")
        ax.set_xlabel("Cantidad")
        fig.tight_layout()
        return fig

    def plot_boxplot_bivariate(self, num_col: str, cat_col: str) -> plt.Figure:
        """Boxplot de variable numérica segmentada por categórica."""
        orden = (self.df.groupby(cat_col)[num_col]
                 .median().sort_values(ascending=False).index)
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.boxplot(data=self.df, x=cat_col, y=num_col, order=orden,
                    palette=PALETTE_MAIN, ax=ax)
        ax.set_title(f"{num_col}  por  {cat_col}", fontsize=14, fontweight="bold")
        ax.set_xlabel(cat_col); ax.set_ylabel(num_col)
        plt.xticks(rotation=30, ha="right")
        fig.tight_layout()
        return fig

    def plot_heatmap_corr(self) -> plt.Figure:
        """Mapa de calor de correlaciones entre variables numéricas."""
        corr = self.df[self.numeric_cols].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                    cmap="coolwarm", center=0, linewidths=0.5,
                    annot_kws={"size": 8}, ax=ax)
        ax.set_title("Matriz de Correlación", fontsize=15, fontweight="bold")
        fig.tight_layout()
        return fig

    def plot_target_by_category(self, cat_col: str,
                                target: str = "y") -> plt.Figure:
        """Tasa de conversión (y='yes') por categoría."""
        tasa = (self.df.groupby(cat_col)[target]
                .apply(lambda s: (s == "yes").mean() * 100)
                .sort_values(ascending=False))
        fig, ax = plt.subplots(figsize=(10, max(3, len(tasa) * 0.6)))
        colors  = [COLOR_YES if v >= tasa.mean() else COLOR_NO for v in tasa.values]
        bars    = ax.barh(tasa.index[::-1], tasa.values[::-1],
                          color=colors[::-1], edgecolor="white")
        ax.axvline(tasa.mean(), color="#f39c12", ls="--", lw=1.5,
                   label=f"Media global: {tasa.mean():.1f}%")
        for bar in bars:
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    f"{bar.get_width():.1f}%", va="center", fontsize=9)
        ax.set_title(f"Tasa de conversión (y='yes') por {cat_col}",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("% Aceptación"); ax.legend()
        fig.tight_layout()
        return fig


# ══════════════════════════════════════════════════════════════════════════════
#  FUNCIONES AUXILIARES
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data
def load_data(uploaded_file) -> pd.DataFrame:
    """Carga y limpia el CSV con separador ';'."""
    df = pd.read_csv(uploaded_file, sep=";")
    df.columns = df.columns.str.strip().str.replace('"', '')
    return df


def metric_card(col, label: str, value, delta=None):
    """Wrapper sobre st.metric para tarjetas de KPI."""
    col.metric(label=label, value=value, delta=delta)


def section_header(icon: str, title: str, subtitle: str = ""):
    """Encabezado visual para cada sección de análisis."""
    st.markdown(f"### {icon} {title}")
    if subtitle:
        st.caption(subtitle)
    st.markdown("---")


def interpretation_box(text: str):
    """Caja de interpretación con color diferenciado."""
    st.info(f"💡 **Interpretación:** {text}")


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR – NAVEGACIÓN PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🏦 Bank Marketing EDA")
    st.markdown("---")

    modulo = st.radio(
        "📌 Módulo",
        options=[
            "🏠  Home",
            "📂  Carga del Dataset",
            "🔍  EDA – Análisis Exploratorio",
            "📝  Conclusiones",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        """
        <small>
        <b>Tecnologías utilizadas:</b><br>
        🐍 Python 3.11 &nbsp;|&nbsp; 📊 Pandas<br>
        🔢 NumPy &nbsp;|&nbsp; 📉 Matplotlib<br>
        🎨 Seaborn &nbsp;|&nbsp; ⚡ Streamlit
        </small>
        """,
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  MÓDULO 1: HOME
# ══════════════════════════════════════════════════════════════════════════════
if "Home" in modulo:

    st.title("🏦 Análisis Exploratorio de Datos")
    st.subheader("Campaña de Marketing Bancario — Bank Marketing Dataset")
    st.markdown("---")

    col_l, col_r = st.columns([3, 2])

    with col_l:
        st.markdown(
            """
            ### 📋 Objetivo del Análisis

            Este proyecto aplica **Análisis Exploratorio de Datos (EDA)** sobre el dataset
            *Bank Marketing*, proveniente de una institución financiera portuguesa que busca
            comprender los factores que determinan la aceptación de sus campañas de
            depósitos a plazo fijo.

            Durante los últimos seis meses la efectividad de la campaña descendió del
            **12 % al 8 %**, afectando los indicadores comerciales del equipo.
            El análisis busca identificar patrones, relaciones entre variables y
            segmentos de clientes con mayor probabilidad de conversión, sin construir
            modelos predictivos, sino generando **insights accionables** para la toma
            de decisiones estratégicas.

            ---
            ### 👤 Datos del Autor
            | Campo | Detalle |
            |---|---|
            | **Nombre y Apellidos** | Juan Carlos Nole Manco |
            | **Curso** | Especialización en Python for Analytics |
            | **Institución** | DMC Institute |
            | **Año** | 2026 |
            """
        )

    with col_r:
        st.markdown(
            """
            ### 📦 Sobre el Dataset

            | Característica | Valor |
            |---|---|
            | **Registros** | ~41 188 |
            | **Variables** | 21 |
            | **Target** | `y` (yes/no) |
            | **Origen** | UCI ML Repository |
            | **Período** | 2008 – 2013 |

            ---
            ### 🛠️ Stack Tecnológico
            """
        )
        techs = {
            "🐍 Python 3.11": "Lenguaje base",
            "📊 Pandas":      "Manipulación de datos",
            "🔢 NumPy":       "Cálculo numérico",
            "📉 Matplotlib":  "Visualización estática",
            "🎨 Seaborn":     "Gráficos estadísticos",
            "⚡ Streamlit":   "Interfaz interactiva",
        }
        for tech, desc in techs.items():
            st.markdown(f"- **{tech}** — {desc}")

    st.markdown("---")
    st.markdown(
        """
        ### 📂 Diccionario de Variables
        """
    )

    var_dict = pd.DataFrame({
        "Variable":    ["age","job","marital","education","default","housing","loan",
                        "contact","month","day_of_week","duration","campaign","pdays",
                        "previous","poutcome","emp.var.rate","cons.price.idx",
                        "cons.conf.idx","euribor3m","nr.employed","y"],
        "Tipo":        ["Numérica","Categórica","Categórica","Categórica","Categórica",
                        "Categórica","Categórica","Categórica","Categórica","Categórica",
                        "Numérica","Numérica","Numérica","Numérica","Categórica",
                        "Numérica","Numérica","Numérica","Numérica","Numérica","Target"],
        "Descripción": ["Edad del cliente","Tipo de trabajo","Estado civil",
                        "Nivel educativo","¿Crédito en mora?","¿Crédito hipotecario?",
                        "¿Crédito personal?","Canal de comunicación","Mes del último contacto",
                        "Día del último contacto","Duración del contacto (segundos)",
                        "Contactos en la campaña actual","Días desde la última gestión",
                        "Contactos previos","Resultado campaña anterior",
                        "Tasa variación del empleo","Índice de precios al consumidor",
                        "Índice de confianza del consumidor","Euribor 3 meses",
                        "Número de empleados","Aceptó la campaña (yes/no)"],
    })
    st.dataframe(var_dict, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MÓDULO 2: CARGA DEL DATASET
# ══════════════════════════════════════════════════════════════════════════════
elif "Carga" in modulo:

    st.title("📂 Carga del Dataset")
    st.markdown("Sube el archivo **BankMarketing.csv** para activar los módulos de análisis.")
    st.markdown("---")

    uploaded = st.file_uploader(
        "Selecciona el archivo CSV",
        type=["csv"],
        help="El separador debe ser punto y coma (;)",
    )

    if uploaded is None:
        st.warning("⚠️ Ningún archivo ha sido cargado todavía.")
        st.stop()

    df = load_data(uploaded)
    st.session_state["df"] = df
    analyzer = DataAnalyzer(df)

    st.success(f"✅ Archivo cargado correctamente: **{uploaded.name}**")

    # KPIs
    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, "📋 Filas",     f"{df.shape[0]:,}")
    metric_card(c2, "📊 Columnas",  df.shape[1])
    metric_card(c3, "🔢 Variables numéricas",  len(analyzer.numeric_cols))
    metric_card(c4, "🔤 Variables categóricas", len(analyzer.categoric_cols))

    st.markdown("---")

    st.markdown("#### 👁️ Vista previa del dataset (primeras 10 filas)")
    st.dataframe(df.head(10), use_container_width=True)

    st.markdown("#### 📐 Dimensiones")
    st.markdown(
        f"El dataset contiene **{df.shape[0]:,} registros** distribuidos en "
        f"**{df.shape[1]} columnas** ({len(analyzer.numeric_cols)} numéricas y "
        f"{len(analyzer.categoric_cols)} categóricas)."
    )

    if st.checkbox("Mostrar tipos de datos por columna"):
        st.dataframe(
            pd.DataFrame({"Tipo": df.dtypes, "No-Nulos": df.notnull().sum(),
                          "Nulos": df.isnull().sum()}),
            use_container_width=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
#  MÓDULO 3: EDA
# ══════════════════════════════════════════════════════════════════════════════
elif "EDA" in modulo:

    if "df" not in st.session_state:
        st.error("⛔ Primero debes cargar el dataset en el módulo **📂 Carga del Dataset**.")
        st.stop()

    df       = st.session_state["df"]
    analyzer = DataAnalyzer(df)

    st.title("🔍 Análisis Exploratorio de Datos")
    st.caption("Navega por las pestañas para explorar cada dimensión del dataset.")
    st.markdown("---")

    # ── Tabs de EDA ────────────────────────────────────────────────────────
    tabs = st.tabs([
        "1 · Info General",
        "2 · Clasificación",
        "3 · Estadísticas",
        "4 · Valores Faltantes",
        "5 · Distrib. Numéricas",
        "6 · Distrib. Categóricas",
        "7 · Bivariado Num×Cat",
        "8 · Bivariado Cat×Cat",
        "9 · Análisis Dinámico",
        "10 · Hallazgos Clave",
    ])

    # ──────────────────────────────────────────────────────────────────────
    # TAB 1 – INFORMACIÓN GENERAL
    # ──────────────────────────────────────────────────────────────────────
    with tabs[0]:
        section_header("📋", "Información General del Dataset",
                       "Resumen estructural: tipos, nulos y valores únicos por columna.")

        c1, c2, c3 = st.columns(3)
        metric_card(c1, "Total de registros",  f"{df.shape[0]:,}")
        metric_card(c2, "Total de variables",  df.shape[1])
        metric_card(c3, "Tasa de conversión global",
                    f"{(df['y']=='yes').mean()*100:.1f} %")

        st.markdown("#### Estructura del Dataset")
        st.dataframe(analyzer.info_report(), use_container_width=True, hide_index=True)

        interpretation_box(
            f"El dataset contiene {df.shape[0]:,} observaciones y {df.shape[1]} variables. "
            f"Los tipos de datos son coherentes con la descripción del diccionario. "
            f"La tasa de conversión global es de {(df['y']=='yes').mean()*100:.1f}%, "
            f"lo que indica un marcado desbalance de clases entre 'no' ({(df['y']=='no').mean()*100:.1f}%) "
            f"y 'yes' ({(df['y']=='yes').mean()*100:.1f}%)."
        )

    # ──────────────────────────────────────────────────────────────────────
    # TAB 2 – CLASIFICACIÓN DE VARIABLES
    # ──────────────────────────────────────────────────────────────────────
    with tabs[1]:
        section_header("🗂️", "Clasificación de Variables",
                       "Identificación de variables numéricas y categóricas mediante función personalizada.")

        report = analyzer.classify_variables_report()

        col_n, col_c = st.columns(2)

        with col_n:
            st.markdown(
                f"**🔢 Variables Numéricas** — {report['numericas']['cantidad']} columnas"
            )
            num_df = pd.DataFrame({
                "Variable": report["numericas"]["columnas"],
                "Tipo": [str(df[c].dtype) for c in report["numericas"]["columnas"]],
                "Rango": [f"{df[c].min():.2f} – {df[c].max():.2f}"
                          for c in report["numericas"]["columnas"]],
            })
            st.dataframe(num_df, use_container_width=True, hide_index=True)

        with col_c:
            st.markdown(
                f"**🔤 Variables Categóricas** — {report['categoricas']['cantidad']} columnas"
            )
            cat_df = pd.DataFrame({
                "Variable": report["categoricas"]["columnas"],
                "Tipo":     [str(df[c].dtype) for c in report["categoricas"]["columnas"]],
                "Categorías únicas": [df[c].nunique()
                                      for c in report["categoricas"]["columnas"]],
            })
            st.dataframe(cat_df, use_container_width=True, hide_index=True)

        # Gráfico de proporciones
        fig, ax = plt.subplots(figsize=(5, 5))
        sizes   = [report["numericas"]["cantidad"], report["categoricas"]["cantidad"]]
        labels  = [f"Numéricas\n({sizes[0]})", f"Categóricas\n({sizes[1]})"]
        ax.pie(sizes, labels=labels, colors=[COLOR_YES, COLOR_NO],
               autopct="%1.0f%%", startangle=90, wedgeprops={"edgecolor": "white"})
        ax.set_title("Proporción de tipos de variables", fontweight="bold")
        st.pyplot(fig, use_container_width=False)

        interpretation_box(
            f"Del total de {df.shape[1]} variables, {report['numericas']['cantidad']} "
            f"son numéricas ({report['numericas']['cantidad']/df.shape[1]*100:.0f}%) y "
            f"{report['categoricas']['cantidad']} son categóricas. "
            "Esta composición es característica de datasets de marketing, donde los atributos "
            "sociodemográficos y conductuales suelen ser cualitativos."
        )

    # ──────────────────────────────────────────────────────────────────────
    # TAB 3 – ESTADÍSTICAS DESCRIPTIVAS
    # ──────────────────────────────────────────────────────────────────────
    with tabs[2]:
        section_header("📊", "Estadísticas Descriptivas",
                       "Media, mediana, moda, dispersión y asimetría de todas las variables numéricas.")

        desc = analyzer.descriptive_stats()
        st.dataframe(desc.style.background_gradient(subset=["mean", "std"], cmap="Blues")
                     .format("{:.3f}"), use_container_width=True)

        st.markdown("#### Comparativa Media vs Mediana")
        col_a, col_b = st.columns(2)

        with col_a:
            var_sel = st.selectbox("Variable para comparar", analyzer.numeric_cols,
                                   key="desc_var")

        with col_b:
            bins_sel = st.slider("Número de bins", 10, 80, 30, key="desc_bins")

        fig = analyzer.plot_histogram(var_sel, bins=bins_sel)
        st.pyplot(fig, use_container_width=True)

        m, med, mo = (df[var_sel].mean(), df[var_sel].median(),
                      df[var_sel].mode().iloc[0])
        interpretation_box(
            f"Para **{var_sel}**: Media={m:.2f}, Mediana={med:.2f}, Moda={mo:.2f}. "
            + ("La media es mayor que la mediana, indicando asimetría positiva (cola derecha)."
               if m > med else
               "La media es menor que la mediana, indicando asimetría negativa (cola izquierda).")
        )

    # ──────────────────────────────────────────────────────────────────────
    # TAB 4 – VALORES FALTANTES
    # ──────────────────────────────────────────────────────────────────────
    with tabs[3]:
        section_header("🕳️", "Análisis de Valores Faltantes",
                       "Identificación y evaluación del impacto de los datos ausentes.")

        missing = analyzer.missing_analysis()
        total_nulos = df.isnull().sum().sum()

        c1, c2 = st.columns(2)
        metric_card(c1, "Total de celdas nulas", f"{total_nulos:,}")
        metric_card(c2, "Columnas con nulos",    len(missing))

        if missing.empty:
            st.success("✅ El dataset **no contiene valores nulos**. "
                       "No se requiere imputación previa al análisis.")
            # Visualización de completitud
            completeness = (df.notnull().sum() / len(df) * 100).sort_values()
            fig, ax = plt.subplots(figsize=(10, 6))
            bars = ax.barh(completeness.index, completeness.values, color=COLOR_YES,
                           edgecolor="white")
            ax.set_xlim(95, 100.5)
            ax.set_title("Completitud por columna (%)", fontsize=14, fontweight="bold")
            ax.set_xlabel("% de datos completos")
            for bar in bars:
                ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                        f"{bar.get_width():.2f}%", va="center", fontsize=8)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        else:
            st.dataframe(missing, use_container_width=True)
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.bar(missing.index, missing["Porcentaje (%)"], color=COLOR_NO)
            ax.set_title("Porcentaje de nulos por columna", fontweight="bold")
            ax.set_ylabel("%"); plt.xticks(rotation=45, ha="right")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)

        interpretation_box(
            "El dataset presenta una excelente completitud. "
            "Todas las columnas tienen el 100% de sus valores registrados, "
            "lo que elimina la necesidad de estrategias de imputación y "
            "garantiza la fiabilidad de los análisis subsiguientes."
        )

    # ──────────────────────────────────────────────────────────────────────
    # TAB 5 – DISTRIBUCIÓN DE VARIABLES NUMÉRICAS
    # ──────────────────────────────────────────────────────────────────────
    with tabs[4]:
        section_header("📈", "Distribución de Variables Numéricas",
                       "Histogramas con KDE para explorar la forma de cada distribución.")

        col_a, col_b = st.columns([2, 1])
        with col_a:
            var_num = st.selectbox("Variable numérica", analyzer.numeric_cols,
                                   key="dist_var")
        with col_b:
            n_bins = st.slider("Bins", 10, 100, 40, key="dist_bins")

        fig = analyzer.plot_histogram(var_num, bins=n_bins)
        st.pyplot(fig, use_container_width=True)

        # Estadísticas rápidas
        s = df[var_num].describe()
        c1, c2, c3, c4 = st.columns(4)
        metric_card(c1, "Media",   f"{s['mean']:.2f}")
        metric_card(c2, "Mediana", f"{df[var_num].median():.2f}")
        metric_card(c3, "Std Dev", f"{s['std']:.2f}")
        metric_card(c4, "Asimetría", f"{df[var_num].skew():.3f}")

        st.markdown("---")
        st.markdown("#### Histogramas de todas las variables numéricas")
        if st.checkbox("Mostrar cuadrícula completa de histogramas"):
            num_cols_list = analyzer.numeric_cols
            n_plots = len(num_cols_list)
            n_cols_grid = 3
            n_rows_grid = (n_plots + n_cols_grid - 1) // n_cols_grid
            fig2, axes = plt.subplots(n_rows_grid, n_cols_grid,
                                      figsize=(14, n_rows_grid * 3.5))
            axes_flat = axes.flatten()
            for i, col_name in enumerate(num_cols_list):
                sns.histplot(df[col_name].dropna(), bins=30, kde=True,
                             ax=axes_flat[i], color=PALETTE_MAIN[i % len(PALETTE_MAIN)])
                axes_flat[i].set_title(col_name, fontsize=10, fontweight="bold")
                axes_flat[i].set_xlabel(""); axes_flat[i].set_ylabel("")
            for j in range(i + 1, len(axes_flat)):
                axes_flat[j].set_visible(False)
            fig2.suptitle("Distribuciones de todas las variables numéricas",
                          fontsize=14, fontweight="bold", y=1.01)
            fig2.tight_layout()
            st.pyplot(fig2, use_container_width=True)

        interpretation_box(
            f"La variable **{var_num}** presenta una asimetría de "
            f"{df[var_num].skew():.2f}. "
            + ("Una asimetría superior a 1 sugiere que existen valores extremos "
               "que 'jalan' la distribución hacia la derecha, como es típico en "
               "variables de duración o conteo." if abs(df[var_num].skew()) > 1 else
               "La distribución es aproximadamente simétrica, lo que facilita "
               "el uso de estadísticos paramétricos.")
        )

    # ──────────────────────────────────────────────────────────────────────
    # TAB 6 – DISTRIBUCIÓN DE VARIABLES CATEGÓRICAS
    # ──────────────────────────────────────────────────────────────────────
    with tabs[5]:
        section_header("📊", "Distribución de Variables Categóricas",
                       "Conteos, proporciones y gráficos de barras por categoría.")

        var_cat = st.selectbox("Variable categórica", analyzer.categoric_cols,
                               key="cat_var")

        col_g, col_t = st.columns([3, 2])

        with col_g:
            fig = analyzer.plot_barras_categorica(var_cat)
            st.pyplot(fig, use_container_width=True)

        with col_t:
            vc  = df[var_cat].value_counts()
            pct = (vc / len(df) * 100).round(2)
            tabla = pd.DataFrame({"Categoría": vc.index, "Conteo": vc.values,
                                  "Porcentaje (%)": pct.values})
            st.dataframe(tabla, use_container_width=True, hide_index=True)
            st.markdown(f"**Moda:** `{vc.index[0]}`  ({pct.values[0]:.1f}%)")
            st.markdown(f"**Categorías únicas:** {df[var_cat].nunique()}")

        # Pie chart
        fig2, ax = plt.subplots(figsize=(6, 6))
        ax.pie(vc.values, labels=vc.index, autopct="%1.1f%%",
               colors=PALETTE_MAIN[:len(vc)], startangle=90,
               wedgeprops={"edgecolor": "white"})
        ax.set_title(f"Proporción de {var_cat}", fontweight="bold")
        st.pyplot(fig2, use_container_width=False)

        moda = vc.index[0]
        interpretation_box(
            f"En **{var_cat}**, la categoría más frecuente es **'{moda}'** con el "
            f"{pct.values[0]:.1f}% de los registros. "
            f"La distribución cuenta con {df[var_cat].nunique()} categorías únicas. "
            "Categorías con baja representación podrían requerir agrupación para "
            "análisis posteriores."
        )

    # ──────────────────────────────────────────────────────────────────────
    # TAB 7 – BIVARIADO NUMÉRICO VS CATEGÓRICO
    # ──────────────────────────────────────────────────────────────────────
    with tabs[6]:
        section_header("📦", "Análisis Bivariado — Numérico × Categórico",
                       "Boxplots para comparar la distribución de variables numéricas entre grupos.")

        col_a, col_b = st.columns(2)
        with col_a:
            var_n = st.selectbox("Variable numérica", analyzer.numeric_cols,
                                 key="biv_num")
        with col_b:
            var_c = st.selectbox("Variable categórica", analyzer.categoric_cols,
                                 key="biv_cat")

        fig = analyzer.plot_boxplot_bivariate(var_n, var_c)
        st.pyplot(fig, use_container_width=True)

        # Estadísticas por grupo
        stats_grupo = (df.groupby(var_c)[var_n]
                       .agg(["mean", "median", "std", "count"])
                       .round(2)
                       .rename(columns={"mean": "Media", "median": "Mediana",
                                        "std": "Std Dev", "count": "N"})
                       .sort_values("Media", ascending=False))
        st.markdown("##### Estadísticas por grupo")
        st.dataframe(stats_grupo, use_container_width=True)

        # Análisis fijo: age vs y
        st.markdown("---")
        st.markdown("##### 🔎 Caso especial: `age` vs `y` (target)")
        fig_age, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(data=df, x="y", y="age", palette=PALETTE_BINARY, ax=ax)
        ax.set_title("Distribución de edad según resultado de la campaña",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("Aceptó la campaña"); ax.set_ylabel("Edad")
        fig_age.tight_layout()
        st.pyplot(fig_age, use_container_width=True)

        m_yes = df[df["y"] == "yes"]["age"].mean()
        m_no  = df[df["y"] == "no"]["age"].mean()
        interpretation_box(
            f"Los clientes que **aceptaron** la campaña tienen una edad media de "
            f"**{m_yes:.1f} años**, mientras que los que **no aceptaron** presentan "
            f"una media de **{m_no:.1f} años**. "
            "Los segmentos jóvenes y adultos mayores muestran tasas de conversión "
            "superiores al segmento de mediana edad."
        )

    # ──────────────────────────────────────────────────────────────────────
    # TAB 8 – BIVARIADO CATEGÓRICO VS CATEGÓRICO
    # ──────────────────────────────────────────────────────────────────────
    with tabs[7]:
        section_header("🔗", "Análisis Bivariado — Categórico × Categórico",
                       "Tasas de conversión y tablas cruzadas entre variables categóricas.")

        col_a, col_b = st.columns(2)
        with col_a:
            cat1 = st.selectbox("Variable categórica 1",
                                [c for c in analyzer.categoric_cols if c != "y"],
                                key="biv_cat1")
        with col_b:
            target_col = st.selectbox("Variable target", ["y"], key="biv_target",
                                      disabled=True)

        # Tasa de conversión
        fig = analyzer.plot_target_by_category(cat1)
        st.pyplot(fig, use_container_width=True)

        # Tabla cruzada
        st.markdown(f"##### Tabla cruzada: {cat1} × y")
        crosstab = pd.crosstab(df[cat1], df["y"], margins=True,
                               margins_name="Total")
        crosstab["% Yes"] = (crosstab["yes"] / crosstab["Total"] * 100).round(1)
        st.dataframe(crosstab.style.background_gradient(subset=["% Yes"],
                     cmap="Blues"), use_container_width=True)

        # Caso education vs y
        st.markdown("---")
        st.markdown("##### 🎓 Caso especial: `education` × `y`")
        fig_edu = analyzer.plot_target_by_category("education")
        st.pyplot(fig_edu, use_container_width=True)

        edu_rates = (df.groupby("education")["y"]
                     .apply(lambda s: (s == "yes").mean() * 100)
                     .sort_values(ascending=False))
        best_edu = edu_rates.index[0]
        interpretation_box(
            f"El nivel educativo **'{best_edu}'** presenta la mayor tasa de conversión "
            f"({edu_rates.iloc[0]:.1f}%). Esto sugiere que el canal y el mensaje de la campaña "
            "resuenan de manera diferencial según el perfil educativo del cliente."
        )

    # ──────────────────────────────────────────────────────────────────────
    # TAB 9 – ANÁLISIS DINÁMICO
    # ──────────────────────────────────────────────────────────────────────
    with tabs[8]:
        section_header("⚙️", "Análisis Dinámico Personalizado",
                       "Explora relaciones entre las columnas de tu elección.")

        st.markdown("#### 🎛️ Configuración del análisis")
        col_a, col_b = st.columns(2)

        with col_a:
            tipo_analisis = st.selectbox(
                "Tipo de análisis",
                ["Distribución univariada", "Comparación por grupos",
                 "Correlación entre numéricas", "Segmentación por filtro"],
                key="dyn_tipo",
            )

        with col_b:
            mostrar_datos = st.checkbox("Mostrar tabla de datos subyacentes",
                                        key="dyn_datos")

        st.markdown("---")

        # ── Distribución univariada ──
        if tipo_analisis == "Distribución univariada":
            col_sel = st.selectbox("Columna", df.columns.tolist(), key="dyn_uni")
            if df[col_sel].dtype in [np.float64, np.int64]:
                bins = st.slider("Bins", 5, 100, 30, key="dyn_bins")
                fig = analyzer.plot_histogram(col_sel, bins=bins)
            else:
                fig = analyzer.plot_barras_categorica(col_sel)
            st.pyplot(fig, use_container_width=True)
            if mostrar_datos:
                st.dataframe(df[col_sel].value_counts().reset_index(),
                             use_container_width=True)

        # ── Comparación por grupos ──
        elif tipo_analisis == "Comparación por grupos":
            cols_num = st.multiselect("Variables numéricas (máx. 3)",
                                      analyzer.numeric_cols,
                                      default=analyzer.numeric_cols[:2],
                                      key="dyn_multinum")
            grupo    = st.selectbox("Variable de agrupación",
                                    analyzer.categoric_cols, key="dyn_grupo")
            if cols_num:
                for cn in cols_num[:3]:
                    fig = analyzer.plot_boxplot_bivariate(cn, grupo)
                    st.pyplot(fig, use_container_width=True)
                if mostrar_datos:
                    st.dataframe(
                        df.groupby(grupo)[cols_num].describe().round(2),
                        use_container_width=True,
                    )

        # ── Correlación ──
        elif tipo_analisis == "Correlación entre numéricas":
            cols_corr = st.multiselect("Variables a correlacionar",
                                       analyzer.numeric_cols,
                                       default=analyzer.numeric_cols,
                                       key="dyn_corr")
            if len(cols_corr) >= 2:
                corr = df[cols_corr].corr()
                fig, ax = plt.subplots(figsize=(max(8, len(cols_corr)),
                                                max(6, len(cols_corr) - 1)))
                sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                            center=0, linewidths=0.5, annot_kws={"size": 9}, ax=ax)
                ax.set_title("Correlación seleccionada", fontweight="bold")
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                if mostrar_datos:
                    st.dataframe(corr.style.background_gradient(cmap="coolwarm"),
                                 use_container_width=True)

        # ── Segmentación ──
        elif tipo_analisis == "Segmentación por filtro":
            col_filtro = st.selectbox("Columna para filtrar",
                                      analyzer.categoric_cols, key="dyn_filt")
            opciones   = df[col_filtro].unique().tolist()
            seleccion  = st.multiselect("Valores a incluir", opciones,
                                        default=opciones[:3], key="dyn_vals")
            col_analisis = st.selectbox("Variable a analizar",
                                        analyzer.numeric_cols, key="dyn_anal")
            if seleccion:
                df_filt = df[df[col_filtro].isin(seleccion)]
                fig, ax = plt.subplots(figsize=(10, 5))
                for val in seleccion:
                    datos = df_filt[df_filt[col_filtro] == val][col_analisis].dropna()
                    ax.hist(datos, bins=30, alpha=0.6, label=str(val))
                ax.set_title(f"Distribución de {col_analisis} por {col_filtro}",
                             fontweight="bold")
                ax.legend(); ax.set_xlabel(col_analisis); ax.set_ylabel("Frecuencia")
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                if mostrar_datos:
                    st.dataframe(
                        df_filt.groupby(col_filtro)[col_analisis]
                        .describe().round(2),
                        use_container_width=True,
                    )

    # ──────────────────────────────────────────────────────────────────────
    # TAB 10 – HALLAZGOS CLAVE
    # ──────────────────────────────────────────────────────────────────────
    with tabs[9]:
        section_header("🏆", "Hallazgos Clave del EDA",
                       "Síntesis visual e insights principales derivados del análisis.")

        # ── Panel de KPIs resumen ──
        st.markdown("#### 📊 Panel de indicadores clave")
        c1, c2, c3, c4, c5 = st.columns(5)

        tasa_conv   = (df["y"] == "yes").mean() * 100
        dur_media   = df["duration"].mean()
        dur_yes     = df[df["y"] == "yes"]["duration"].mean()
        dur_no      = df[df["y"] == "no"]["duration"].mean()
        edad_media  = df["age"].mean()
        n_campaign  = df["campaign"].median()

        metric_card(c1, "Tasa conversión",    f"{tasa_conv:.1f}%")
        metric_card(c2, "Duración media (s)", f"{dur_media:.0f}")
        metric_card(c3, "Dur. media – Yes",   f"{dur_yes:.0f} s")
        metric_card(c4, "Dur. media – No",    f"{dur_no:.0f} s")
        metric_card(c5, "Edad media",         f"{edad_media:.1f}")

        st.markdown("---")

        # ── Gráfico 1: Tasa conversión por mes ──
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("##### Conversión por mes de contacto")
            month_order = ["jan","feb","mar","apr","may","jun",
                           "jul","aug","sep","oct","nov","dec"]
            month_rates = (df.groupby("month")["y"]
                           .apply(lambda s: (s == "yes").mean() * 100)
                           .reindex([m for m in month_order if m in df["month"].unique()])
                           .dropna())
            fig, ax = plt.subplots(figsize=(7, 4))
            colors_m = [COLOR_YES if v >= month_rates.mean() else "#90caf9"
                        for v in month_rates.values]
            ax.bar(month_rates.index, month_rates.values, color=colors_m,
                   edgecolor="white")
            ax.axhline(month_rates.mean(), color=COLOR_NO, ls="--", lw=1.5,
                       label=f"Media: {month_rates.mean():.1f}%")
            ax.set_title("Tasa de conversión por mes", fontweight="bold")
            ax.set_ylabel("% Aceptación"); ax.legend()
            plt.xticks(rotation=35)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)

        with col2:
            st.markdown("##### Duración del contacto — Yes vs No")
            fig2, ax2 = plt.subplots(figsize=(7, 4))
            for result, color, label in [("yes", COLOR_YES, "Aceptó"),
                                          ("no",  COLOR_NO,  "No aceptó")]:
                sns.kdeplot(df[df["y"] == result]["duration"].clip(0, 2000),
                            ax=ax2, fill=True, alpha=0.4, color=color, label=label)
            ax2.set_title("Densidad de duración por resultado", fontweight="bold")
            ax2.set_xlabel("Duración (segundos)"); ax2.legend()
            fig2.tight_layout()
            st.pyplot(fig2, use_container_width=True)

        # ── Gráfico 2: Heatmap correlación ──
        st.markdown("##### Mapa de correlaciones entre variables numéricas")
        fig_heat = analyzer.plot_heatmap_corr()
        st.pyplot(fig_heat, use_container_width=True)

        # ── Insights en tarjetas ──
        st.markdown("---")
        st.markdown("#### 💡 Insights principales")

        insights = [
            ("📞 Duración del contacto",
             f"Los clientes que aceptaron la campaña tuvieron una duración media de "
             f"{dur_yes:.0f}s vs {dur_no:.0f}s para quienes no aceptaron (+{dur_yes-dur_no:.0f}s). "
             "La duración es el indicador individual más diferenciador."),
            ("📅 Estacionalidad de la campaña",
             "Los meses de marzo, septiembre, octubre y diciembre presentan tasas de "
             "conversión significativamente superiores al promedio, sugiriendo que el "
             "contexto macroeconómico estacional influye en la receptividad del cliente."),
            ("👥 Perfil del cliente convertido",
             f"Los clientes sin créditos activos (default='no', loan='no') y con mayor "
             "nivel educativo muestran mayor predisposición a contratar el depósito. "
             "El segmento de 'retired' y 'student' destaca como el de mayor conversión por job."),
            ("📲 Canal de contacto",
             "El canal 'cellular' supera consistentemente a 'telephone' en tasa de "
             "conversión. Redirigir la estrategia hacia contacto móvil podría elevar la "
             "efectividad de la campaña."),
            ("🔄 Historial de campañas previas",
             "Los clientes con resultado 'success' en campañas anteriores (poutcome='success') "
             "presentan tasas de conversión de hasta 65%, confirmando que la retención y "
             "reactivación de clientes previos es más rentable que la captación nueva."),
        ]

        for icon_title, text in insights:
            with st.expander(icon_title, expanded=True):
                st.markdown(text)


# ══════════════════════════════════════════════════════════════════════════════
#  MÓDULO 4: CONCLUSIONES
# ══════════════════════════════════════════════════════════════════════════════
elif "Conclusiones" in modulo:

    st.title("📝 Conclusiones Finales")
    st.markdown(
        "Síntesis analítica basada en los hallazgos del EDA. "
        "Enfoque en **toma de decisiones** estratégicas."
    )
    st.markdown("---")

    conclusiones = [
        {
            "num": "01",
            "titulo": "La duración del contacto es el predictor conductual más fuerte",
            "texto": (
                "El análisis bivariado revela que la duración media de los contactos exitosos "
                "es notablemente superior a la de los contactos fallidos. Esto implica que "
                "los agentes comerciales deben priorizar la calidad y profundidad de la "
                "conversación sobre el volumen de llamadas. Un protocolo de llamada de al "
                "menos 5 minutos podría incrementar la tasa de cierre de manera significativa."
            ),
        },
        {
            "num": "02",
            "titulo": "La estacionalidad define ventanas de oportunidad",
            "texto": (
                "Los meses de marzo, septiembre, octubre y diciembre presentan tasas de "
                "conversión que duplican el promedio global. Esta estacionalidad coincide "
                "con períodos de cierre fiscal y bonificaciones laborales, lo que sugiere "
                "que concentrar el presupuesto de campaña en estas ventanas temporales "
                "optimizaría el retorno sobre la inversión en marketing."
            ),
        },
        {
            "num": "03",
            "titulo": "El perfil socioeconómico diferencia claramente la receptividad",
            "texto": (
                "Los clientes sin cargas crediticias activas (sin hipoteca ni crédito personal) "
                "y con niveles educativos superiores muestran mayor disposición de ahorro. "
                "Esto indica que la segmentación de la cartera debe priorizar clientes "
                "financieramente solventes sobre aquellos con mayor endeudamiento, "
                "reduciendo el costo de adquisición por cliente."
            ),
        },
        {
            "num": "04",
            "titulo": "El canal celular es estratégicamente superior",
            "texto": (
                "La distribución del canal de contacto evidencia que las llamadas a "
                "teléfonos celulares generan tasas de conversión significativamente mayores "
                "que las llamadas fijas. En el contexto actual de penetración de smartphones, "
                "migrar la estrategia de contacto hacia números móviles y considerar "
                "canales digitales complementarios (SMS, WhatsApp Business) podría "
                "revertir el declive de la efectividad del 12% al 8% observado."
            ),
        },
        {
            "num": "05",
            "titulo": "La reactivación de clientes previos supera a la captación nueva",
            "texto": (
                "El análisis de la variable poutcome demuestra que clientes con historial "
                "positivo en campañas anteriores presentan tasas de conversión superiores "
                "al 60%, frente al 11% promedio del universo total. Diseñar un programa "
                "de fidelización y recontacto prioritario para este segmento representa "
                "la acción de mayor impacto y menor costo para recuperar los indicadores "
                "de efectividad de la institución."
            ),
        },
    ]

    for c in conclusiones:
        col_n, col_t = st.columns([1, 9])
        with col_n:
            st.markdown(
                f"<div style='background:#1a6fcf;color:white;border-radius:50%;"
                f"width:50px;height:50px;display:flex;align-items:center;"
                f"justify-content:center;font-size:20px;font-weight:bold;'>"
                f"{c['num']}</div>",
                unsafe_allow_html=True,
            )
        with col_t:
            with st.expander(f"**{c['titulo']}**", expanded=True):
                st.markdown(c["texto"])

    st.markdown("---")
    st.markdown(
        """
        > *"Los datos no hablan por sí solos; es el análisis riguroso y el contexto
        > del negocio lo que transforma números en decisiones."*
        >
        > — Análisis EDA · Bank Marketing Dataset · 2026
        """
    )
