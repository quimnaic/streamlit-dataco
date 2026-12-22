# ACA N° 1 — Aprendizaje Automático & Redes Neuronales (DataCo Smart Supply Chain ERP)

**CUN — Especialización en Inteligencia Artificial** | **Docente:** Hamilton Rivera Flor  
**Integrantes (Grupo 6):** Jesús Arley Mora Tejada, Elsa Matilde Ojeda Herrera, Angie Juliana Pinilla Flórez, Angela Susana Sandoval Tellez y Edwin Alexander Quimbay Lamprea.

## Estructura del Proyecto
- `ACA1_DataCo_SupplyChain_3Modelos_ML_DL.ipynb`: Notebook reproducible y documentado con EDA, limpieza sin fuga de datos (*zero data leakage*), ingeniería de 77 características y entrenamiento comparativo (**Regresión Logística**, **XGBoost** y **Red Neuronal Profunda MLP**).
- `app.py` y `requirements.txt`: Aplicación interactiva en **Streamlit** para simulación en tiempo real y recomendaciones prescriptivas SCM/ERP.
- `models/`: Preprocesador (`ColumnTransformer`) y los 3 modelos serializados (`.joblib`) + métricas (`project_artifacts.json`).
- `Poster_ACA1_Grupo_6_DataCo_ML.pdf` (y editable `Poster_Editable_ACA1_Grupo_6_DataCo_ML.pptx`): **Póster Infográfico Académico oficial para entregar en C Digital**.
- `Libreto_Video_ACA1_ML_DataCo_Grupo_6.docx`: Guion cronometrado (4:20 min) para los 5 integrantes con demo en vivo.

## Ejecución Local
Doble clic en `ejecutar_app.bat` o ejecutar en terminal:
```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Despliegue Rápido en GitHub + Streamlit Community Cloud
1. Subir esta carpeta a un repositorio público de GitHub (nota: `models/` ya contiene los modelos entrenados livianos listos para producción, por lo que `app.py` corre instantáneamente en Streamlit Cloud sin necesidad de subir el CSV crudo de 95 MB).
2. En [share.streamlit.io](https://share.streamlit.io), conectar el repositorio seleccionando `app.py` como archivo principal.
3. Abrir `Poster_Editable_ACA1_Grupo_6_DataCo_ML.pptx`, reemplazar los 3 enlaces públicos en el recuadro inferior derecho (GitHub, Streamlit Cloud y YouTube) y guardar como PDF (`Poster_ACA1_Grupo_6_DataCo_ML.pdf`) para subirlo a **C Digital**.
