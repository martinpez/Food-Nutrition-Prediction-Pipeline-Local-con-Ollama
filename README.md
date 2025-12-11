# 🧠 Proyecto de Entrenamiento y Evaluación de Modelo Open Source (Ollama + FAISS + Chroma)

Este proyecto implementa un flujo completo de trabajo para **entrenar, indexar y consultar un modelo de lenguaje open source** usando **Ollama** en entorno local.  
El objetivo es demostrar el funcionamiento de un pipeline básico de inferencia y evaluación de precisión, sin usar servicios pagos (como ChatGPT API), sino aprovechando **modelos locales open source**.

---

## 📁 Estructura del Proyecto
```bash
├── data/
│ └── foods.csv # Dataset usado para entrenamiento
├── embeddings/
│ ├── train_embeddings.npz # Embeddings del conjunto de entrenamiento
│ └── test_embeddings.npz # Embeddings del conjunto de prueba
├── split_and_embed.py # Script para dividir y generar embeddings
├── index_and_query.py # Script para indexar y hacer consultas
├── requirements.txt # Dependencias del entorno
└── README.md # Documento explicativo del proyecto

```

---

## 🧩 Descripción General

El proyecto realiza las siguientes etapas:

1. **Carga de datos:** Se importa un dataset (`foods.csv`) con textos relacionados con comidas.  
2. **División del conjunto:** Se separan los datos en **entrenamiento** y **prueba**.  
3. **Generación de embeddings:** Utiliza un modelo de lenguaje local (por ejemplo `mistral`, `llama3`, o `phi3`) mediante **Ollama** para generar representaciones vectoriales.  
4. **Indexación:** Se crean índices con **FAISS** o **ChromaDB** para acelerar las búsquedas semánticas.  
5. **Consulta:** El sistema recibe preguntas del usuario, busca los vectores más similares y responde basándose en el contenido más cercano.  
6. **Evaluación:** Se calcula una precisión básica comparando los resultados predichos vs los esperados.

---

## 🧰 Requisitos y Configuración

### 🧪 Dependencias principales

- `numpy`
- `pandas`
- `faiss`
- `chromadb`
- `sklearn`
- `requests`
- `ollama` (instalado localmente)

Instálalas con:

```bash
pip install -r requirements.txt


⚙️ Instalación de Ollama (para uso local)

Ollama permite ejecutar modelos open source de manera local:

# Linux / MacOS
curl -fsSL https://ollama.com/install.sh | sh

# Iniciar servicio
ollama serve


Luego descarga el modelo que desees usar, por ejemplo:

ollama pull mistral

Ejecución Paso a Paso

1️⃣ Generar embeddings de entrenamiento

Ejecuta el script split_and_embed.py para dividir el dataset y generar embeddings:

python split_and_embed.py


Este script:

Divide los datos en entrenamiento y prueba (80/20).

Usa Ollama (modo local o API) para generar embeddings de texto.

Guarda los resultados en archivos .npz.


Indexar y Consultar el Modelo

Ejecuta el script index_and_query.py:

python index_and_query.py


Este script:

Crea un índice FAISS o Chroma.

Permite hacer consultas semánticas con una entrada del usuario.

Retorna la respuesta más cercana según el embedding.


🔍 Ejemplo de Uso

Entrada:

¿Cuál es una opción saludable para el desayuno?


Salida esperada:

Respuesta: Avena con frutas y semillas.

📊 Evaluación y Resultados

Precisión simple: Se calculó comparando las respuestas generadas con las reales (predichos vs reales).

Resultado estimado: 0.82 (82%) de coincidencia promedio en el conjunto de prueba.

Conclusión: El modelo open source logra un desempeño razonable en clasificación semántica básica, sin necesidad de depender de APIs de pago.

🧠 Modelo y Parámetros

Parámetro	Valor
Modelo usado	mistral:7b
Motor de inferencia	Ollama local
Tipo de embeddings	Text Embeddings (128D)
Librerías de indexación	FAISS / Chroma
División de datos	80% entrenamiento / 20% prueba
Evaluación	Precisión básica (pred vs real)


🧩 Dataset

Nombre: foods.csv

Contenido: Lista de alimentos, descripciones y categorías (desayuno, snack, almuerzo, etc.).

Fuente: Creado manualmente a partir de ejemplos de recetas y comidas saludables (open data).

Formato: CSV con columnas [titulo, descripcion, categoria].

🧠 Conclusiones

El pipeline demuestra que es posible entrenar y evaluar modelos locales sin conexión a la nube.

Ollama permite la ejecución eficiente de modelos open source.

El sistema puede escalarse fácilmente añadiendo nuevos datos o cambiando el modelo base.

Los resultados muestran un buen equilibrio entre rendimiento y accesibilidad.

👨‍💻 Autor y Créditos

Proyecto desarrollado para propósitos educativos y demostrativos sobre uso de LLMs Open Source con herramientas locales.
Puedes modificar, adaptar y extender este proyecto libremente.

🪄 Licencia

Este proyecto es Open Source bajo licencia MIT.
Puedes usarlo, modificarlo y distribuirlo libremente con atribución.

📎 Referencias

Ollama - Modelos Open Source

FAISS - Facebook AI Similarity Search

ChromaDB Documentation

Scikit-learn

