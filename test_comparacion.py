import pandas as pd
import numpy as np
from pathlib import Path
import glob

# --- CONFIGURACIÓN ---
PARTIAL_DIR = Path("outputs/primary/features/parciales_por_sujeto")
DIRECTOR_CSV = Path("C:/Users/Usuario/Desktop/parkinson/ParkinsonEEG_RomanAugust2026/outputs/full/ordinal/metrics/subject_electrode_mean_metrics.csv")
PARTICIPANTS_TSV = Path("kaggle/participants.tsv")

def comparar():
    meta = pd.read_csv(PARTICIPANTS_TSV, sep="\t")
    meta = meta.rename(columns={"participant_id": "subject_id", "GROUP": "group"})
    group_map = dict(zip(meta["subject_id"], meta["group"]))

    archivos = sorted(glob.glob(str(PARTIAL_DIR / "*_metricas.csv")))
    if not archivos:
        print(f"❌ No hay archivos parciales en {PARTIAL_DIR}")
        return
    
    print(f"Encontrados {len(archivos)} archivos parciales.")
    dfs = [pd.read_csv(f) for f in archivos]
    df_mio = pd.concat(dfs, ignore_index=True)
    df_mio["group"] = df_mio["subject_id"].map(group_map)
    
    df_mio_global = df_mio[df_mio["band"] == "broadband"].copy()
    metric_cols = [c for c in df_mio_global.columns if c.startswith("global_")]
    
    df_mio_subject = df_mio_global.groupby(["subject_id", "group"])[metric_cols].mean().reset_index()
    
    df_dir = pd.read_csv(DIRECTOR_CSV)
    if 'subject_id' not in df_dir.columns and 'participant_id' in df_dir.columns:
        df_dir = df_dir.rename(columns={'participant_id': 'subject_id'})
    
    merged = pd.merge(df_mio_subject, df_dir, on="subject_id", suffixes=("_mio", "_dir"))
    
    print(f"\nSujetos en común: {len(merged)}")
    print(f"Sujetos: {merged['subject_id'].tolist()}")
    
    print("\n=== COMPARACIÓN VALOR A VALOR (Tus datos vs Director) ===\n")
    
    # Mapeo correcto de columnas (sin sufijo _mio para tus datos)
    for metrica in ["entropy", "complexity", "fisher_information"]:
        col_mio = f"global_{metrica}"  # <-- CORREGIDO: sin _mio
        col_dir = metrica              # <-- CORREGIDO: sin sufijo
        
        if col_mio not in merged.columns:
            print(f"⚠️ {metrica}: no está en tus datos ({col_mio})")
            continue
        if col_dir not in merged.columns:
            print(f"⚠️ {metrica}: no está en el CSV del director ({col_dir})")
            continue
        
        print(f"--- {metrica} ---")
        print(f"{'Sujeto':<12} | {'Grupo':<10} | {'Tú':<10} | {'Director':<10} | {'Diferencia':<10}")
        print("-" * 65)
        
        for _, row in merged.iterrows():
            diff = row[col_mio] - row[col_dir]
            print(f"{row['subject_id']:<12} | {row['group_mio']:<10} | {row[col_mio]:<10.4f} | {row[col_dir]:<10.4f} | {diff:<10.4f}")
        print()

if __name__ == "__main__":
    comparar()