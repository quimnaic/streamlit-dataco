# ACA N° 1 — Aprendizaje Automático & Redes Neuronales (DataCo Smart Supply Chain ERP)

**CUN — Especialización en Inteligencia Artificial** | **Docente:** Hamilton Rivera Flor  
**Integrantes (Grupo 6):** Jesús Arley Mora Tejada, Elsa Matilde Ojeda Herrera, Angie Juliana Pinilla Flórez, Angela Susana Sandoval Tellez y Edwin Alexander Quimbay Lamprea.

## Estructura del Proyecto
- `ACA1_DataCo_SupplyChain_3Modelos_ML_DL.ipynb`: Notebook reproducible y documentado con EDA, limpieza sin fuga de datos (*zero data leakage*), ingeniería de 77 características y entrenamiento comparativo (**Regresión Logística**, **XGBoost** y **Red Neuronal Profunda MLP**).
- `app.py` y `requirements.txt`: Aplicación interactiva en **Streamlit** para simulación en tiempo real y recomendaciones prescriptivas SCM/ERP.
- `models/`: Preprocesador (`ColumnTransformer`) y los 3 modelos serializados (`.joblib`) + métricas (`project_artifacts.json`).
- `Poster_ACA1_Grupo_6_DataCo_ML.pdf` (y editable `Poster_Editable_ACA1_Grupo_6_DataCo_ML.pptx`): **Póster Infográfico Académico oficial para entregar en C Digital**.
- `Libreto_Video_ACA1_ML_DataCo_Grupo_6.docx`: Guion cronometrado (4:20 min) para los 5 integrantes con demo en vivo.

## Enlaces Oficiales Publicados
- **Aplicación Interactiva en Vivo (Streamlit Cloud):** https://app-dataco-fbkmgcteuvsrnsd2ehzrx2.streamlit.app/
- **Repositorio de Código Fuente y Modelos (GitHub):** https://github.com/quimnaic/streamlit-dataco

## Ejecución Local
Doble clic en `ejecutar_app.bat` o ejecutar en terminal:
```bash
pip install -r requirements.txt
python -m streamlit run app.py
```
