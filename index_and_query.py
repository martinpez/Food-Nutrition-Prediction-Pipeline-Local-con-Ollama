#!/usr/bin/env python3
"""
index_and_query.py
- Carga data_out/train_embeddings.npz
- Construye índice (FAISS o CHROMA)
- Para cada fila de data/test.csv:
    - genera embedding
    - recupera top_k vecinos
    - construye prompt y llama a llama3.1 local
    - salva predicción + raw + vecino más cercano en data_out/predictions.jsonl
"""

import os
import json
import time
from typing import List, Dict, Any
import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

# ---------- Config ----------
TRAIN_EMB_NPZ = "data_out/train_embeddings.npz"
TEST_CSV = "data/test.csv"
PREDICTIONS_OUT = "data_out/predictions.jsonl"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = "nomic-embed-text:latest"
LLAMA_MODEL = "llama3.1:8b"   # Asegúrate de tenerlo descargado (ollama pull ...)
TOP_K = 3
USE_FAISS = True   # Si False, usa Chroma (si lo instalaste)
FAISS_INDEX_FILE = "data_out/faiss_index.faiss"
# ----------------------------

def load_train_embeddings(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} no encontrado. Ejecuta split_and_embed.py primero.")
    data = np.load(path, allow_pickle=True)
    ids = data["ids"]
    embeddings = data["embeddings"]
    metas = json.loads(data["meta"].tolist())
    return ids, embeddings, metas

def build_faiss_index(embeddings: np.ndarray):
    try:
        import faiss
    except Exception as e:
        raise ImportError("Faiss no está instalado o no se pudo importar. Instala faiss-cpu o usa Chroma.") from e
    d = embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(embeddings)
    faiss.write_index(index, FAISS_INDEX_FILE)
    return index

def query_faiss(index, emb: np.ndarray, k: int = 3):
    import faiss
    D, I = index.search(emb.reshape(1, -1).astype(np.float32), k)
    return D[0], I[0]

def call_ollama_embeddings_single(text: str):
    url = f"{OLLAMA_URL}/api/embeddings"
    headers = {"Content-Type": "application/json"}
    payload = {"model": EMBED_MODEL, "prompt": text}
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=30)
        r.raise_for_status()
    except Exception:
        # retry with input
        payload = {"model": EMBED_MODEL, "input": text}
        r = requests.post(url, headers=headers, json=payload, timeout=30)
        r.raise_for_status()
    resp = r.json()
    # extract embedding robustly
    emb = None
    if isinstance(resp, dict):
        for key in ("embedding","embeddings","data"):
            if key in resp:
                if key == "embedding":
                    emb = resp["embedding"]
                elif key == "embeddings":
                    emb = resp["embeddings"][0]
                elif key == "data":
                    if isinstance(resp["data"], list) and 'embedding' in resp["data"][0]:
                        emb = resp["data"][0]['embedding']
    elif isinstance(resp, list) and len(resp)>0 and 'embedding' in resp[0]:
        emb = resp[0]['embedding']
    if emb is None:
        raise ValueError(f"No se obtuvo embedding: {resp}")
    return np.array(emb, dtype=np.float32)

def build_prompt(neighbor_meta: Dict[str,Any], test_row: Dict[str,Any]) -> str:
    """
    Construye un prompt estable y claro que incluya:
    - contexto: vecino más cercano (todas sus columnas)
    - instrucción: "Devuelve UN JSON estricto con estas claves..."
    - Ejemplo pequeño de formato JSON (sin valores reales)
    """
    cols = ["Food Items","Energy kcal","Carbs","Protein(g)","Fat(g)","Freesugar(g)","Fibre(g)","Cholestrol(mg)","Calcium(mg)"]
    context_lines = [f"{k}: {neighbor_meta.get(k,'')}" for k in cols]
    context = "\n".join(context_lines)
    prompt = f"""
Contexto (vecino más similar):
{context}

Tienes que completar los valores nutricionales para el siguiente ítem de prueba (no inventes columnas distintas). El ítem de prueba tiene estas otras columnas: {json.dumps(test_row)}.

INSTRUCCIÓN IMPORTANTE: Devuelve **únicamente** un objeto JSON válido (nada más, sin explicación, sin texto extra) con las claves EXACTAS (en este orden y con estos nombres):
Food Items, Energy_kcal, Carbs_g, Protein_g, Fat_g, Freesugar_g, Fibre_g, Cholestrol_mg, Calcium_mg

Ejemplo de formato (solo para que sigas el esquema — usa números cuando correspondan):
{{ 
  "Food Items": "Nombre del alimento",
  "Energy_kcal": 123,
  "Carbs_g": 12.3,
  "Protein_g": 4.5,
  "Fat_g": 2.1,
  "Freesugar_g": 1.0,
  "Fibre_g": 0.5,
  "Cholestrol_mg": 10,
  "Calcium_mg": 30
}}

Si algún valor no se puede inferir, pon null, pero no quiebres el JSON.
"""
    return prompt.strip()

def call_ollama_generate(prompt: str, model: str = "llama3.1:8b"):
    url = f"{OLLAMA_URL}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        # Opciones útiles; ajustar si es necesario
        "options": {"temperature": 0.0, "num_predict": 256}
    }
    r = requests.post(url, json=payload, timeout=120)
    r.raise_for_status()
    resp = r.json()
    # respuesta tipica: {'model':.., 'created_at':..., 'response': '...json...'}
    if 'response' in resp:
        return resp['response']
    # fallback
    if 'message' in resp and 'content' in resp['message']:
        return resp['message']['content']
    # si no tiene response, devolver str completo
    return json.dumps(resp)

def main():
    ids, embeddings, metas = load_train_embeddings(TRAIN_EMB_NPZ)
    # Construir índice:
    if USE_FAISS:
        import faiss
        index = build_faiss_index(embeddings)
    else:
        # Implementación sencilla para Chroma alternativa:
        import chromadb
        client = chromadb.Client()
        collection = client.create_collection("foods_collection")
        # add expects list of ids and embeddings
        collection.add(documents=[json.dumps(m) for m in metas],
                       embeddings=embeddings.tolist(),
                       ids=[str(i) for i in ids])
    # Procesar test
    df_test = pd.read_csv(TEST_CSV)
    out_f = open(PREDICTIONS_OUT, "w", encoding="utf-8")
    for idx, row in tqdm(df_test.iterrows(), total=len(df_test), desc="Query test rows"):
        test_row = row.to_dict()
        # Generar embedding para test (usar concatenacion de columnas como en train)
        text = ", ".join([f"{col}: {test_row[col]}" for col in df_test.columns])
        try:
            test_emb = call_ollama_embeddings_single(text)
        except Exception as e:
            print("Error generando embedding para fila", idx, e)
            continue
        # Buscar vecinos
        if USE_FAISS:
            D, I = query_faiss(index, test_emb, k=TOP_K)
            neighbor_idx = int(I[0])
            neighbor_meta = metas[neighbor_idx]
            neighbors = [{"idx": int(i), "dist": float(d), "meta": metas[int(i)]} for d,i in zip(D, I)]
        else:
            # Chroma query
            res = collection.query(query_embeddings=[test_emb.tolist()], n_results=TOP_K, include=["documents","distances"])
            # res structure depends; simplify to first result
            neighbor_meta = json.loads(res["documents"][0][0])
            neighbors = []
            for i, doc in enumerate(res["documents"][0]):
                neighbors.append({"idx": i, "dist": res["distances"][0][i], "meta": json.loads(doc)})

        # Construir prompt (usar vecino más cercano)
        prompt = build_prompt(neighbor_meta, test_row)
        # Llamar LLM
        try:
            raw_response = call_ollama_generate(prompt, model=LLAMA_MODEL)
        except Exception as e:
            print("Error generando con LLM:", e)
            raw_response = f"ERROR: {e}"
        # Guardar JSONL: incluir test_row, raw_response, vecino más cercano
        out_obj = {
            "test_index": int(idx),
            "test_row": test_row,
            "nearest_neighbor": neighbor_meta,
            "neighbors": neighbors,
            "raw_model_output": raw_response
        }
        out_f.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
        out_f.flush()
        time.sleep(0.1)
    out_f.close()
    print(f"Predicciones guardadas en {PREDICTIONS_OUT}")

if __name__ == "__main__":
    main()
