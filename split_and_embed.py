#!/usr/bin/env python3
"""
split_and_embed.py
- Lee data/all.csv
- Divide 80% train / 20% test con seed fijo
- Genera embeddings para train usando Ollama (nomic-embed-text:latest) via REST
- Guarda train.csv, test.csv y data_out/train_embeddings.npz
"""

import os
import json
import time
from typing import List, Dict, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import requests
from tqdm import tqdm

# ---------- Config ----------
INPUT_CSV = "data/foods.csv"
TRAIN_CSV = "data/train.csv"
TEST_CSV = "data/test.csv"
OUT_EMB = "data_out/train_embeddings.npz"   # .npz con arrays: ids, embeddings, meta
SEED = 42
BATCH_SIZE = 64
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")  # cambiar si necesario
EMBED_MODEL = "nomic-embed-text:latest"  # o "nomic-embed-text"
TIMEOUT = 30
# ----------------------------

def ensure_dirs():
    os.makedirs("data", exist_ok=True)
    os.makedirs("data_out", exist_ok=True)

def load_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"No existe {path}. Coloca tu CSV en esa ruta.")
    df = pd.read_csv(path)
    return df

def split_save(df: pd.DataFrame):
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, shuffle=True)
    train.to_csv(TRAIN_CSV, index=False)
    test.to_csv(TEST_CSV, index=False)
    print(f"Train guardado: {TRAIN_CSV} ({len(train)} filas). Test guardado: {TEST_CSV} ({len(test)} filas).")
    return train.reset_index(drop=True), test.reset_index(drop=True)

def call_ollama_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Llama a la API de Ollama embeddings.
    Maneja variantes de payload ('prompt' o 'input') y extrae .embedding si la respuesta tiene esa forma.
    """
    url = f"{OLLAMA_URL}/api/embeddings"
    headers = {"Content-Type": "application/json"}
    results = []
    for txt in texts:
        payload = {"model": EMBED_MODEL, "prompt": txt}
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=TIMEOUT)
            r.raise_for_status()
        except Exception as e:
            # Retry with "input" field (algunas versiones usan "input")
            try:
                payload = {"model": EMBED_MODEL, "input": txt}
                r = requests.post(url, headers=headers, json=payload, timeout=TIMEOUT)
                r.raise_for_status()
            except Exception as e2:
                raise RuntimeError(f"Error llamando embeddings a Ollama: {e} / {e2}")
        resp = r.json()
        # Respuesta puede ser dict con 'embedding' o {'embeddings': [...] } o lista.
        emb = None
        # Manejo robusto:
        if isinstance(resp, dict):
            if 'embedding' in resp:
                emb = resp['embedding']
            elif 'embeddings' in resp and isinstance(resp['embeddings'], list):
                emb = resp['embeddings'][0]
            elif 'data' in resp and isinstance(resp['data'], list) and 'embedding' in resp['data'][0]:
                emb = resp['data'][0]['embedding']
            elif 'response' in resp and isinstance(resp['response'], dict) and 'embedding' in resp['response']:
                emb = resp['response']['embedding']
        elif isinstance(resp, list) and len(resp) > 0:
            # intentar extraer embedding del primer elemento
            if isinstance(resp[0], dict) and 'embedding' in resp[0]:
                emb = resp[0]['embedding']
        if emb is None:
            raise ValueError(f"No se pudo extraer embedding de la respuesta: {json.dumps(resp)[:500]}")
        results.append(emb)
        time.sleep(0.01)  # pequeño sleep para no saturar
    return results

def batch_embeddings(texts: List[str], batch_size: int = 64):
    all_emb = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Generando embeddings (batches)"):
        batch = texts[i:i+batch_size]
        emb = call_ollama_embeddings(batch)
        all_emb.extend(emb)
    return all_emb

def main():
    ensure_dirs()
    df = load_csv(INPUT_CSV)
    train, test = split_save(df)
    # Concatenar columnas en un texto para embedding (puedes ajustar)
    train_texts = []
    metas = []
    for idx, row in train.iterrows():
        text = ", ".join([f"{col}: {row[col]}" for col in train.columns])
        train_texts.append(text)
        metas.append(row.to_dict())
    # Embeddings (batched)
    embeddings = batch_embeddings(train_texts, batch_size=BATCH_SIZE)
    arr = np.array(embeddings, dtype=np.float32)
    ids = np.arange(len(arr)).astype(int)
    # Guardar .npz
    np.savez_compressed(OUT_EMB, ids=ids, embeddings=arr, meta=json.dumps(metas))
    print(f"Embeddings guardados en {OUT_EMB} (shape={arr.shape})")

if __name__ == "__main__":
    main()
