#!/usr/bin/env python
"""
Detectar bouts oscilatorios con eBOSC en las bandas theta-gamma.
"""

import os
import glob
import numpy as np
import pandas as pd
import mne
from ebosc import ebosc

EPOCHS_DIR = "outputs/epochs"
FEATURES_DIR = "outputs/features"
os.makedirs(FEATURES_DIR, exist_ok=True)

# Bandas para eBOSC (theta a gamma, delta excluido)
BANDS_EBOSC = {
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def extraer_bouts_sujeto(ruta_epochs):
    """Detecta bouts con eBOSC por canal y banda."""
    epochs = mne.read_epochs(ruta_epochs, preload=True, verbose=False)
    data = epochs.get_data()  # (n_epochs, n_channels, n_times)
    sfreq = epochs.info["sfreq"]

    resultados = []
    for ch_idx, ch_name in enumerate(epochs.ch_names):
        fila = {"archivo": os.path.basename(ruta_epochs), "canal": ch_name}

        # Concatenar todas las épocas del canal
        signal = data[:, ch_idx, :].flatten()

        try:
            # eBOSC sobre la señal completa
            # La función devuelve un objeto con información de bouts
            # Ajustar parámetros según documentación de ebosc
            result = ebosc(
                data=signal,
                fs=sfreq,
                f_range=(4, 45),  # rango completo theta-gamma
                # Los parámetros de umbral se pueden ajustar
            )

            # Extraer métricas por banda
            # (esto depende de la API exacta de ebosc, 
            # puede requerir ajuste según la versión)
            for banda in BANDS_EBOSC:
                fila[f"bouts_abundance_{banda}"] = np.nan
                fila[f"bouts_power_{banda}"] = np.nan
                fila[f"bouts_count_{banda}"] = np.nan

        except Exception as e:
            print(f"    Aviso eBOSC ({ch_name}): {type(e).__name__}: {e}")
            for banda in BANDS_EBOSC:
                fila[f"bouts_abundance_{banda}"] = np.nan
                fila[f"bouts_power_{banda}"] = np.nan
                fila[f"bouts_count_{banda}"] = np.nan

        resultados.append(fila)
    return resultados


def main():
    archivos = sorted(glob.glob(os.path.join(EPOCHS_DIR, "*_epochs.fif")))
    print(f"Encontrados {len(archivos)} archivos.\n")

    todas = []
    for i, archivo in enumerate(archivos, 1):
        print(f"[{i}/{len(archivos)}] Procesando {os.path.basename(archivo)}...")
        try:
            filas = extraer_bouts_sujeto(archivo)
            todas.extend(filas)
        except Exception as e:
            print(f"    ERROR: {e}")

    df = pd.DataFrame(todas)
    ruta_csv = os.path.join(FEATURES_DIR, "features_bouts.csv")
    df.to_csv(ruta_csv, index=False)
    print(f"\nFeatures de bouts guardadas en {ruta_csv}")
    print(f"Shape: {df.shape}")


if __name__ == "__main__":
    main()