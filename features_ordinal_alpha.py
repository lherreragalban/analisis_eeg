#!/usr/bin/env python
"""
Features ordinales en banda alpha, D=6, para todos los sujetos.
Replica las 4 features de las figuras del paper usando ordpy.
"""

import os
import glob
import numpy as np
import pandas as pd
import mne
import ordpy
from scipy.signal import butter, filtfilt

EPOCHS_DIR = "outputs/epochs"
FEATURES_DIR = "outputs/features"
os.makedirs(FEATURES_DIR, exist_ok=True)

ALPHA = (8.0, 13.0)
D = 6
TAU = 1


def filtrar_alpha(sig, sfreq):
    nyq = sfreq / 2
    b, a = butter(4, [ALPHA[0] / nyq, ALPHA[1] / nyq], btype="band")
    return filtfilt(b, a, sig)


def procesar_canal(sig, sfreq):
    sig_a = filtrar_alpha(sig, sfreq)
    sig_a = (sig_a - sig_a.mean()) / (sig_a.std() + 1e-12)

    H = ordpy.permutation_entropy(sig_a, dx=D, taux=TAU, normalized=True)
    H_fs, F = ordpy.fisher_shannon(sig_a, dx=D, taux=TAU)
    H_c, C = ordpy.complexity_entropy(sig_a, dx=D, taux=TAU)
    WPE = ordpy.weighted_permutation_entropy(sig_a, dx=D, taux=TAU)

    return {
        "entropy_D6_alpha": H,
        "fisher_D6_alpha": F,
        "wpe_D6_alpha": WPE,
        "complexity_D6_alpha": C,
    }


def procesar_sujeto(ruta_epochs):
    epochs = mne.read_epochs(ruta_epochs, preload=True, verbose=False)
    data = epochs.get_data()
    sfreq = epochs.info["sfreq"]

    filas = []
    for ch_idx, ch in enumerate(epochs.ch_names):
        sig = data[:, ch_idx, :].flatten()
        fila = {"archivo": os.path.basename(ruta_epochs), "canal": ch}
        try:
            fila.update(procesar_canal(sig, sfreq))
        except Exception as e:
            print(f"    Aviso {ch}: {e}")
            for k in ["entropy_D6_alpha", "fisher_D6_alpha",
                      "wpe_D6_alpha", "complexity_D6_alpha"]:
                fila[k] = np.nan
        filas.append(fila)
    return filas


def main():
    archivos = sorted(glob.glob(os.path.join(EPOCHS_DIR, "*_epochs.fif")))
    print(f"Encontrados {len(archivos)} archivos.\n")

    todas = []
    for i, archivo in enumerate(archivos, 1):
        print(f"[{i}/{len(archivos)}] {os.path.basename(archivo)}")
        try:
            todas.extend(procesar_sujeto(archivo))
        except Exception as e:
            print(f"    ERROR: {e}")

    df = pd.DataFrame(todas)
    ruta = os.path.join(FEATURES_DIR, "features_ordinal_alpha_D6.csv")
    df.to_csv(ruta, index=False)
    print(f"\n✅ Guardado: {ruta}")
    print(f"  Shape: {df.shape}")
    print(f"  NaNs:\n{df.isna().sum()}")
    print(f"\n  Resumen:")
    print(df[["entropy_D6_alpha", "fisher_D6_alpha",
              "wpe_D6_alpha", "complexity_D6_alpha"]].describe())


if __name__ == "__main__":
    main()