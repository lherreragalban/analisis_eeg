#!/usr/bin/env python
"""
Módulo 2: Cálculo de las 4 métricas de teoría de la información.
- Entropía de Shannon (ordinal)
- Complejidad (Jensen-Shannon)
- Fisher Information
- Weighted Permutation Entropy (WPE)
Filtra cada época independientemente (1-50 Hz) y usa ordpy.
"""
import os
import glob
import numpy as np
import pandas as pd
import mne
import ordpy
from scipy.signal import butter, sosfiltfilt
from pathlib import Path

# ---------------- Configuración ----------------
EPOCHS_DIR = Path("outputs/primary/epochs")
FEATURES_DIR = Path("outputs/primary/features")
FEATURES_DIR.mkdir(parents=True, exist_ok=True)

# Bandas (adaptadas a tu filtro de 1-50 Hz)
BANDS = {
    "delta": [1.0, 4.0],
    "theta": [4.0, 8.0],
    "alpha": [8.0, 13.0],
    "beta":  [13.0, 30.0],
    "gamma": [30.0, 50.0] 
}

# CANALES A EXCLUIR (Mastoides y Respiración)
# Esto evita que aparezcan como outliers en los topomaps
CANALES_A_IGNORAR = ['I1', 'I2', 'Iz', 'Resp']

D = 6       # Dimensión de embembedding (D=6 primario)
TAU = 1     # Delay

def filtrar_epoca(data_3d, sfreq, low, high):
    """Filtra cada época independientemente usando Butterworth SOS (cero fase)."""
    nyq = sfreq / 2.0
    sos = butter(4, [low/nyq, high/nyq], btype="band", output="sos")
    return sosfiltfilt(sos, data_3d, axis=-1)

def calcular_4_metricas(signal):
    """Calcula Entropía, Complejidad, Fisher y WPE."""
    # Normalizar (z-score)
    signal = (signal - signal.mean()) / (signal.std() + 1e-12)
    
    try:
        # 1. Shannon Entropy (normalizada 0-1)
        H = ordpy.permutation_entropy(signal, dx=D, taux=TAU, normalized=True)
        
        # 2. Complexity (Jensen-Shannon)
        _, C = ordpy.complexity_entropy(signal, dx=D, taux=TAU)
        
        # 3. Fisher Information
        _, F = ordpy.fisher_shannon(signal, dx=D, taux=TAU)
        
        # 4. Weighted Permutation Entropy
        try:
            WPE = ordpy.weighted_permutation_entropy(signal, dx=D, taux=TAU)
        except AttributeError:
            WPE = np.nan
            
        return H, C, F, WPE
    except Exception as e:
        return np.nan, np.nan, np.nan, np.nan

def main():
    archivos = sorted(glob.glob(str(EPOCHS_DIR / "*_epochs.fif")))
    print(f"Procesando {len(archivos)} archivos de épocas...")
    
    resultados = []
    
    for i, archivo in enumerate(archivos, 1):
        nombre = Path(archivo).stem.replace("_epochs", "")
        
        # Parsear ID (el grupo lo traemos después desde participants.tsv)
        partes = nombre.split("_")
        subject_id = partes[0]
        
        print(f"[{i}/{len(archivos)}] Calculando métricas para {subject_id}...")
        
        epochs = mne.read_epochs(archivo, preload=True, verbose=False)
        
        # --- FILTRAR LOS ELECTRODOS OUTLIERS ---
        # Solo nos quedamos con los electrodos que no están en la lista
        canales_validos = [ch for ch in epochs.ch_names if ch not in CANALES_A_IGNORAR]
        epochs_clean = epochs.copy().pick_channels(canales_validos)
        
        data = epochs_clean.get_data() # (n_epochs, n_channels_validos, n_times)
        sfreq = epochs_clean.info["sfreq"]
        
        for band, (low, high) in BANDS.items():
            # Filtrar cada época independientemente
            data_filt = filtrar_epoca(data, sfreq, low, high)
            
            for ch_idx, ch_name in enumerate(epochs_clean.ch_names):
                # Extraer señal del canal (concatenando épocas ya filtradas)
                sig = data_filt[:, ch_idx, :].flatten()
                
                # Calcular las 4 métricas
                H, C, F, WPE = calcular_4_metricas(sig)
                
                resultados.append({
                    "subject_id": subject_id,
                    "band": band,
                    "electrode": ch_name,
                    "entropy": H,
                    "complexity": C,
                    "fisher_information": F,
                    "weighted_permutation_entropy": WPE
                })
                
    df = pd.DataFrame(resultados)
    salida = FEATURES_DIR / "metricas_ordinales_raw.csv"
    df.to_csv(salida, index=False)
    print(f"\n✅ Métricas guardadas en: {salida}")
    print(f"Shape: {df.shape}")
    print(f"Columnas: {list(df.columns)}")

if __name__ == "__main__":
    main()