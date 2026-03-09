# 🏦 Bank Marketing — Análisis Exploratorio de Datos

> **Especialización Python for Analytics · DMC Institute · 2026**

---

## 📌 Descripción del Proyecto

Aplicación interactiva construida con **Streamlit** para el Análisis Exploratorio de Datos (EDA)
del dataset *Bank Marketing*, correspondiente a una campaña de depósitos a plazo fijo de una
institución bancaria portuguesa (2008–2013).

El objetivo es identificar patrones y relaciones entre variables que expliquen la caída en la
efectividad de la campaña (de 12% a 8%), sin construir modelos predictivos.

---

## 🗂️ Estructura del Repositorio

```
bank-marketing-eda/
├── app.py                  # Aplicación principal Streamlit
├── BankMarketing.csv       # Dataset (separador ;)
├── requirements.txt        # Dependencias Python
└── README.md               # Este archivo
```

---

## 🛠️ Tecnologías Utilizadas

| Tecnología | Versión | Uso |
|---|---|---|
| Python | 3.11+ | Lenguaje base |
| Streamlit | ≥1.32 | Interfaz interactiva |
| Pandas | ≥2.1 | Manipulación de datos |
| NumPy | ≥1.26 | Cálculo numérico |
| Matplotlib | ≥3.8 | Visualización estática |
| Seaborn | ≥0.13 | Gráficos estadísticos |

---

## 🚀 Instrucciones de Ejecución

### 1. Clonar el repositorio
```bash
git clone https://github.com/tu-usuario/bank-marketing-eda.git
cd bank-marketing-eda
```

### 2. Crear entorno virtual (recomendado)
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 4. Ejecutar la aplicación
```bash
streamlit run app.py
```

La app se abrirá en `http://localhost:8501`

---

## 📊 Módulos de la Aplicación

| Módulo | Descripción |
|---|---|
| 🏠 Home | Presentación del proyecto, autor y diccionario de variables |
| 📂 Carga del Dataset | Upload del CSV, validación y vista previa |
| 🔍 EDA | 10 ítems de análisis con visualizaciones interactivas |
| 📝 Conclusiones | 5 conclusiones estratégicas basadas en el EDA |

### Pestañas del EDA

1. **Info General** — Estructura, tipos y conteo de nulos
2. **Clasificación** — Variables numéricas vs. categóricas
3. **Estadísticas** — Media, mediana, moda, asimetría
4. **Valores Faltantes** — Completitud del dataset
5. **Distribuciones Numéricas** — Histogramas con KDE
6. **Distribuciones Categóricas** — Barras y proporciones
7. **Bivariado Num × Cat** — Boxplots por grupo
8. **Bivariado Cat × Cat** — Tasas de conversión cruzadas
9. **Análisis Dinámico** — Exploración personalizada
10. **Hallazgos Clave** — KPIs, correlaciones e insights

---

## 🔑 Conceptos Aplicados

- ✅ Variables, tipos de datos y f-strings
- ✅ Funciones personalizadas (`classify_variables_report`, `descriptive_stats`, etc.)
- ✅ **POO**: Clase `DataAnalyzer` con propiedades y métodos encapsulados
- ✅ NumPy y Pandas (`.describe()`, `.groupby()`, `.corr()`, etc.)
- ✅ Matplotlib y Seaborn (histogramas, boxplots, heatmap, KDE)
- ✅ Estadística descriptiva (media, mediana, moda, CV, asimetría)
- ✅ Widgets Streamlit: `sidebar`, `tabs`, `columns`, `selectbox`,
  `multiselect`, `slider`, `checkbox`, `file_uploader`

---

## 💡 Hallazgos Principales

1. La **duración del contacto** es el diferenciador conductual más fuerte
2. Existen **ventanas estacionales** con conversión hasta 2× el promedio
3. El **perfil sin deudas y con educación superior** convierte más
4. El **canal celular** supera consistentemente al teléfono fijo
5. Los clientes con **historial exitoso previo** convierten al ~65%

---



---

*Proyecto desarrollado como portafolio profesional — Especialización Python for Analytics · DMC Institute · 2026*
