#!/usr/bin/env python3
"""
evaluate.py
- Lee data_out/predictions.jsonl
- Para cada predicción:
    - intenta extraer el objeto JSON desde raw_model_output
    - normaliza claves y convierte a tipos (números o None)
- Calcula MAE y MSE por columna numérica y cuenta de predicciones válidas
- Genera baseline (valores del vecino más cercano) y calcula sus métricas
- Guarda summary en data_out/evaluation_summary.json
"""

import json
import re
from typing import Optional, Tuple, Dict, Any, List
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

PREDICTIONS_IN = "data_out/predictions.jsonl"
EVAL_OUT = "data_out/evaluation_summary.json"

NUMERIC_MAP = {
    "Energy_kcal": float,
    "Carbs_g": float,
    "Protein_g": float,
    "Fat_g": float,
    "Freesugar_g": float,
    "Fibre_g": float,
    "Cholestrol_mg": float,
    "Calcium_mg": float
}
# Keys mapping tolerant (en caso el modelo devuelva nombres ligeramente distintos)
KEY_TRANSLATIONS = {
    "Energy kcal": "Energy_kcal",
    "Energy_kcal": "Energy_kcal",
    "Carbs": "Carbs_g",
    "Carbs_g": "Carbs_g",
    "Protein(g)": "Protein_g",
    "Protein_g": "Protein_g",
    "Fat(g)": "Fat_g",
    "Fat_g": "Fat_g",
    "Freesugar(g)": "Freesugar_g",
    "Freesugar_g": "Freesugar_g",
    "Fibre(g)": "Fibre_g",
    "Fibre_g": "Fibre_g",
    "Cholestrol(mg)": "Cholestrol_mg",
    "Cholestrol_mg": "Cholestrol_mg",
    "Calcium(mg)": "Calcium_mg",
    "Calcium_mg": "Calcium_mg",
    "Food Items": "Food Items"
}

def extract_json_from_text(text: str) -> Optional[dict]:
    """
    Intenta localizar el primer objeto JSON en text.
    Elimina texto antes/después si hay.
    """
    try:
        # Buscamos la primer llave "{" y la última "}" para intentar parsear substrings
        start = text.find("{")
        if start == -1:
            return None
        # encontrar matching bracket por heurística buscando la última '}' tras start
        end = text.rfind("}")
        if end == -1 or end <= start:
            return None
        candidate = text[start:end+1]
        # remover bytes invisibles
        candidate = candidate.strip()
        return json.loads(candidate)
    except Exception:
        # fallback: intentar con regex para encontrar {...}
        m = re.search(r"(\{.*\})", text, flags=re.DOTALL)
        if not m:
            return None
        try:
            return json.loads(m.group(1))
        except Exception:
            return None

def to_numeric(v):
    if v is None:
        return None
    try:
        return float(v)
    except Exception:
        try:
            # limpiar comas o texto
            v2 = re.sub(r"[^\d\.\-]", "", str(v))
            return float(v2) if v2 not in ("", ".", "-") else None
        except Exception:
            return None

def normalize_pred(pred_obj: dict) -> dict:
    out = {}
    for k, v in pred_obj.items():
        # map key
        key_norm = KEY_TRANSLATIONS.get(k.strip(), k.strip())
        out[key_norm] = v
    return out

def main():
    records = []
    with open(PREDICTIONS_IN, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            records.append(obj)
    # Prepare list for metrics
    y_true = {k: [] for k in NUMERIC_MAP.keys()}
    y_pred = {k: [] for k in NUMERIC_MAP.keys()}
    y_pred_baseline = {k: [] for k in NUMERIC_MAP.keys()}
    valid_counts = {k: 0 for k in NUMERIC_MAP.keys()}
    baseline_counts = {k: 0 for k in NUMERIC_MAP.keys()}

    for rec in records:
        test_row = rec["test_row"]
        # build true values mapping
        true_map = {}
        # map test_row column names to evaluation keys
        # Suponemos nombres en CSV como en el enunciado: "Energy kcal", "Carbs", "Protein(g)", ...
        for src_k, v in test_row.items():
            if src_k in KEY_TRANSLATIONS:
                mapped = KEY_TRANSLATIONS[src_k]
                if mapped in NUMERIC_MAP:
                    true_map[mapped] = to_numeric(v)
        # Baseline from nearest_neighbor (usar las mismas traducciones)
        neighbor = rec.get("nearest_neighbor", {})
        baseline_map = {}
        for src_k, v in neighbor.items():
            mapped = KEY_TRANSLATIONS.get(src_k, None)
            if mapped in NUMERIC_MAP:
                baseline_map[mapped] = to_numeric(v)

        # Parse model output
        raw = rec.get("raw_model_output", "")
        parsed = extract_json_from_text(raw)
        parsed_norm = {}
        if parsed:
            parsed_norm = normalize_pred(parsed)
        # fill arrays
        for k in NUMERIC_MAP.keys():
            true_v = true_map.get(k, None)
            # model prediction
            pred_v = None
            if parsed_norm:
                # try possible key names mapping from user-specified spec
                if k in parsed_norm:
                    pred_v = to_numeric(parsed_norm[k])
                else:
                    # try alternative names (e.g., "Carbs"->Carbs_g)
                    for alt in KEY_TRANSLATIONS:
                        if KEY_TRANSLATIONS.get(alt) == k and alt in parsed_norm:
                            pred_v = to_numeric(parsed_norm[alt])
            # baseline
            base_v = baseline_map.get(k, None)

            # append for metrics only if true_v is numeric
            if true_v is not None:
                y_true[k].append(true_v)
                y_pred[k].append(pred_v if pred_v is not None else np.nan)
                y_pred_baseline[k].append(base_v if base_v is not None else np.nan)
                if pred_v is not None:
                    valid_counts[k] += 1
                if base_v is not None:
                    baseline_counts[k] += 1

    # Compute metrics
    summary = {"metrics": {}, "counts": {"pred_valid": valid_counts, "baseline_valid": baseline_counts}}

    for k in NUMERIC_MAP.keys():
        true_arr = np.array(y_true[k], dtype=np.float64)
        pred_arr = np.array(y_pred[k], dtype=np.float64)
        base_arr = np.array(y_pred_baseline[k], dtype=np.float64)

        # Remove NaNs for calculation
        mask_pred = ~np.isnan(pred_arr)
        mask_base = ~np.isnan(base_arr)

        if mask_pred.sum() > 0:
            mae_pred = float(mean_absolute_error(true_arr[mask_pred], pred_arr[mask_pred]))
            mse_pred = float(mean_squared_error(true_arr[mask_pred], pred_arr[mask_pred]))
        else:
            mae_pred = None
            mse_pred = None

        if mask_base.sum() > 0:
            mae_base = float(mean_absolute_error(true_arr[mask_base], base_arr[mask_base]))
            mse_base = float(mean_squared_error(true_arr[mask_base], base_arr[mask_base]))
        else:
            mae_base = None
            mse_base = None

        summary["metrics"][k] = {
            "MAE_model": mae_pred,
            "MSE_model": mse_pred,
            "MAE_baseline": mae_base,
            "MSE_baseline": mse_base,
            "n_true": int(len(true_arr)),
            "n_model_valid": int(mask_pred.sum()),
            "n_baseline_valid": int(mask_base.sum())
        }

    # Save summary
    with open(EVAL_OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Evaluación guardada en {EVAL_OUT}")

if __name__ == "__main__":
    main()

