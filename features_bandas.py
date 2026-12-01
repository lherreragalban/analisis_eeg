#!/usr/bin/env python
"""
Extraer features por banda de frecuencia de las épocas limpias de ds002778.
Incluye gamma (30-45 Hz, limitada por el filtro de limpieza).
Replica el enfoque del README: PSD Welch, potencia relativa, ajuste aperiódico.
"""

import os
import glob
import numpy as np
import pandas as pd
import mne
from specparam import SpectralModel

# ---------------- Configuración ----------------
EPOCHS_DIR = "outputs/epochs"
FEATURES_DIR = "outputs/features"
os.makedirs(FEATURES_DIR, exist_ok=True)

# Bandas canónicas INCLUYENDO gamma
# Gamma: 30-45 Hz por límite del filtro de limpieza
BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

# Rango total para PSD
FMIN, FMAX = 1.0, 45.0

# Rango para ajuste aperiódico (specparam)
FOOOF_FMIN, FOOOF_FMAX = 4.0, 45.0

# Factor de conversión V² -> µV²
UV2_FACTOR = 1e12


def extraer_features_sujeto(ruta_epochs):
    """Extrae features por banda de un sujeto."""
    epochs = mne.read_epochs(ruta_epochs, preload=True, verbose=False)

    # PSD Welch
    psd = epochs.compute_psd(
        method="welch",
        fmin=FMIN,
        fmax=FMAX,
        verbose=False,
    )
    freqs = psd.freqs
    power = psd.get_data()
    power_mean = power.mean(axis=0)

    resultados = []
    for canal_idx, canal in enumerate(psd.ch_names):
        fila = {"archivo": os.path.basename(ruta_epochs), "canal": canal}

        # Potencia absoluta por banda
        for banda, (fmin_b, fmax_b) in BANDS.items():
            mask = (freqs >= fmin_b) & (freqs <= fmax_b)
            potencia_abs = np.trapezoid(power_mean[canal_idx, mask], freqs[mask])
            fila[f"potencia_abs_{banda}"] = potencia_abs

        # Potencia total
        mask_total = (freqs >= FMIN) & (freqs <= FMAX)
        potencia_total = np.trapezoid(
            power_mean[canal_idx, mask_total], freqs[mask_total]
        )

        # Potencia relativa
        for banda in BANDS:
            fila[f"potencia_rel_{banda}"] = (
                fila[f"potencia_abs_{banda}"] / potencia_total
            )

        # Ajuste aperiódico con specparam (API nueva)
        try:
            fm = SpectralModel(
                peak_width_limits=[1.0, 8.0],
                max_n_peaks=6,
                min_peak_height=0.1,
                peak_threshold=2.0,
                aperiodic_mode="fixed",
            )
            # Convertir potencia a µV² antes del ajuste
            power_uv2 = power_mean[canal_idx, mask_total] * UV2_FACTOR
            fm.fit(
                freqs[mask_total],
                power_uv2,
                [FOOOF_FMIN, FOOOF_FMAX],
            )
            # API nueva: acceder a través de .results.params.aperiodic.params
            ap_params = fm.results.params.aperiodic.params
            offset = ap_params[0]
            exponent = ap_params[1]

            fila["aperiodic_exponent"] = exponent
            fila["aperiodic_offset"] = offset
            fila["fooof_r2"] = fm.results.metrics.results.get(
                "gof_rsquared", np.nan
            )
            fila["fooof_error"] = fm.results.metrics.results.get("error_mae", np.nan)
            
        except Exception as e:
            print(f"    Aviso FOOOF ({canal}): {type(e).__name__}: {e}")
            offset = np.nan
            exponent = np.nan
            fila["aperiodic_exponent"] = np.nan
            fila["aperiodic_offset"] = np.nan
            fila["fooof_r2"] = np.nan
            fila["fooof_error"] = np.nan

        # Potencia ajustada por aperiódico para TODAS las bandas
        if not np.isnan(exponent):
            for banda, (fmin_b, fmax_b) in BANDS.items():
                mask_b = (freqs >= fmin_b) & (freqs <= fmax_b)
                log_f = np.log10(freqs[mask_b])
                log_p_aperiodic = offset - exponent * log_f
                p_aperiodic = 10 ** log_p_aperiodic
                # Convertir aperiódico a V² y restar
                p_aperiodic_v2 = p_aperiodic / UV2_FACTOR
                potencia_ajustada = np.trapezoid(
                    np.maximum(
                        power_mean[canal_idx, mask_b] - p_aperiodic_v2, 0
                    ),
                    freqs[mask_b],
                )
                fila[f"potencia_ajustada_{banda}"] = potencia_ajustada
        else:
            for banda in BANDS:
                fila[f"potencia_ajustada_{banda}"] = np.nan

        resultados.append(fila)

    return resultados


def main():
    archivos = sorted(glob.glob(os.path.join(EPOCHS_DIR, "*_epochs.fif")))
    """ archivos = sorted(glob.glob(
    os.path.join(EPOCHS_DIR, "sub-pd3_ses-off_task-rest_epochs.fif")
)) """
    print(f"Encontrados {len(archivos)} archivos de épocas.\n")

    todas_filas = []
    for i, archivo in enumerate(archivos, 1):
        basename = os.path.basename(archivo)
        print(f"[{i}/{len(archivos)}] Procesando {basename}...")
        try:
            filas = extraer_features_sujeto(archivo)
            todas_filas.extend(filas)
        except Exception as e:
            print(f"    ERROR: {e}")

    df = pd.DataFrame(todas_filas)
    ruta_csv = os.path.join(FEATURES_DIR, "features_bandas.csv")
    df.to_csv(ruta_csv, index=False)
    print(f"\nFeatures guardadas en {ruta_csv}")
    print(f"Shape: {df.shape}")
    print(f"Bandas: {list(BANDS.keys())}")
    print(f"\nNaNs por columna:")
    print(df.isna().sum())



if __name__ == "__main__":
    main()