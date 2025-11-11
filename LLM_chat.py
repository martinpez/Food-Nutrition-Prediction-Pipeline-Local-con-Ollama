import os
import pandas as pd
import numpy as np
import faiss
from ollama import Client
from sklearn.model_selection import train_test_split
import pickle

# === CONFIGURACIÓN ===
DATA_PATH = "data/foods.csv"
OUT_DIR = "data_out"
INDEX_PATH = os.path.join(OUT_DIR, "faiss_index.faiss")
EMB_PATH = os.path.join(OUT_DIR, "train_embeddings.pkl")

MODEL_NAME = "llama3:8b"
EMBED_MODEL = "nomic-embed-text:latest"

os.makedirs(OUT_DIR, exist_ok=True)
client = Client()

# === 1. CARGAR DATASET ===
print("📥 Cargando dataset...")
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"No se encuentra el archivo CSV: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
df.columns = [c.strip() for c in df.columns]

cols = [
    'Food Items', 'Energy kcal', 'Carbs', 'Protein(g)', 'Fat(g)',
    'Freesugar(g)', 'Fibre(g)', 'Cholestrol(mg)', 'Calcium(mg)'
]
df = df[[c for c in cols if c in df.columns]].dropna()

# === 2. DIVISIÓN TRAIN/TEST ===
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
print(f"Entrenamiento: {len(train_df)} filas, Evaluación: {len(test_df)} filas")

# === 3. GENERAR / CARGAR EMBEDDINGS ===
def get_embedding(text):
    """Genera embeddings desde Ollama y maneja errores."""
    try:
        resp = client.embeddings(model=EMBED_MODEL, prompt=text)
        return np.array(resp["embedding"], dtype=np.float32)
    except Exception as e:
        print(f"⚠️ Error en embedding: {e}")
        return np.zeros(768, dtype=np.float32)

if not os.path.exists(EMB_PATH):
    print("🧠 Generando embeddings nuevos...")
    texts = [
        f"Alimento: {r['Food Items']}. Energía: {r['Energy kcal']} kcal. "
        f"Carbs: {r['Carbs']}g. Proteínas: {r['Protein(g)']}g. "
        f"Grasas: {r['Fat(g)']}g. Azúcar libre: {r['Freesugar(g)']}g. "
        f"Fibra: {r['Fibre(g)']}g. Colesterol: {r['Cholestrol(mg)']}mg. "
        f"Calcio: {r['Calcium(mg)']}mg."
        for _, r in train_df.iterrows()
    ]

    embeddings = np.array([get_embedding(t) for t in texts])
    with open(EMB_PATH, "wb") as f:
        pickle.dump({"texts": texts, "embeddings": embeddings, "train_df": train_df}, f)
else:
    print("⚡ Cargando embeddings guardados...")
    with open(EMB_PATH, "rb") as f:
        data = pickle.load(f)
        texts = data["texts"]
        embeddings = data["embeddings"]
        train_df = data["train_df"]

# === 4. CREAR / CARGAR ÍNDICE FAISS ===
if not os.path.exists(INDEX_PATH):
    print("🔍 Creando índice FAISS...")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    faiss.write_index(index, INDEX_PATH)
else:
    print("📦 Cargando índice FAISS existente...")
    index = faiss.read_index(INDEX_PATH)

# === 5. FUNCIÓN DE CONSULTA ===
def query_food(question: str, top_k=3):
    query_emb = get_embedding(question).reshape(1, -1)
    distances, indices = index.search(query_emb, top_k)
    
    context = "\n".join([texts[i] for i in indices[0] if i < len(texts)])
    if not context:
        context = "No se encontró información relevante."

    prompt = f"""
Eres un asistente de nutrición experto.
Usa el siguiente contexto sobre alimentos para responder.
Contexto:
{context}

Pregunta:
{question}

Responde solo con texto profesional.
"""

    try:
        response = client.chat(model=MODEL_NAME, messages=[{"role": "user", "content": prompt}])
        print("\n🗣️ Respuesta del modelo:\n")
        print(response["message"]["content"])
    except Exception as e:
        print(f"❌ Error al consultar modelo: {e}")

# === 6. INTERFAZ INTERACTIVA ===
if __name__ == "__main__":
    print("🍽️ Asistente nutricional activo con FAISS + LLaMA local.")
    while True:
        q = input("\n❓ Pregunta sobre alimentos (o 'salir'): ")
        if q.lower() == "salir":
            break
        query_food(q)
