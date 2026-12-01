#!/usr/bin/env python
"""
Limpieza de ds002778 replicando el pipeline del README del codirector
(1-45 Hz, notch 60, 250 Hz, CAR, Infomax extendido, ICLabel, 4s epochs).
Sin gamma.

Arreglos:
- Fallback a n_components=20 si ICA 0.95 falla (sub-pd16_ses-on)
- Preservación del CSV de QC entre ejecuciones
"""

import os
import glob
import numpy as np
import pandas as pd
import mne
from mne.preprocessing import ICA
from mne_icalabel import label_components

# ---------------- Configuración ----------------
BIDS_ROOT  = "data/raw/ds002778"
OUTPUT_DIR = "outputs/epochs"
QC_DIR     = "outputs/qc"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(QC_DIR, exist_ok=True)

FS_NEW         = 250
L_FREQ         = 1.0
H_FREQ         = 50.0        # sin gamma
NOTCH_FREQ     = 60.0        # UCSD
EPOCH_DURATION = 4.0         # 4 s como el README
PTP_THRESHOLD  = 150e-6      # 150 µV peak-to-peak (ajustable)
RANDOM_STATE   = 42

# Canales externos BioSemi a excluir
EXG_CHANNELS = ['EXG1', 'EXG2', 'EXG3', 'EXG4',
                'EXG5', 'EXG6', 'EXG7', 'EXG8']


# ---------------- Funciones ----------------

def detectar_canales_malos(raw, z_thresh=5.0):
    """Detección simple de canales malos por amplitud y correlación."""
    data = raw.get_data(picks="eeg")
    stds = np.std(data, axis=1)
    z = (stds - stds.mean()) / stds.std()
    malos_amp = [raw.ch_names[i] for i in np.where(np.abs(z) > z_thresh)[0]]

    corr = np.corrcoef(data)
    mean_corr = (corr.sum(axis=1) - 1) / (corr.shape[0] - 1)
    z_corr = (mean_corr - mean_corr.mean()) / mean_corr.std()
    malos_corr = [raw.ch_names[i] for i in np.where(z_corr < -z_thresh)[0]]

    return sorted(set(malos_amp + malos_corr))


def limpiar_grabacion(archivo):
    """Pipeline de limpieza completo para un archivo .bdf de ds002778."""
    # 1. Cargar (excluyendo canales externos EXG)
    raw = mne.io.read_raw_bdf(
        archivo, preload=True, verbose=False,
        exclude=EXG_CHANNELS,
    )

    # 2. Seleccionar EEG
    raw.pick_types(eeg=True, eog=False, emg=False, stim=False,
                   misc=False, verbose=False)

    # 3. Remuestrear a 250 Hz
    raw.resample(FS_NEW, npad="auto", verbose=False)

    # 4. Filtro bandpass 1-45 Hz
    raw.filter(L_FREQ, H_FREQ, fir_design="firwin", verbose=False)

    # 5. Notch 60 Hz
    raw.notch_filter(NOTCH_FREQ, fir_design="firwin", verbose=False)

    # 6. Asignar montage estándar 10-20
    montage = mne.channels.make_standard_montage("standard_1020")
    raw.set_montage(montage, match_case=False,
                    on_missing="ignore", verbose=False)

    # 7. Detección de canales malos
    malos = detectar_canales_malos(raw)
    if malos:
        raw.info["bads"] = malos

    # 8. Referencia promedio (CAR) para ICA
    raw.set_eeg_reference("average", projection=False, verbose=False)

    # 9. ICA Infomax extendido (con fallback a n_components fijo)
    try:
        ica = ICA(
            n_components=0.95,
            method="infomax",
            fit_params=dict(extended=True),
            random_state=RANDOM_STATE,
            max_iter="auto",
        )
        ica.fit(raw, verbose=False)
    except Exception as e:
        print(f"    Aviso: ICA 0.95 falló ({type(e).__name__})")
        print(f"    Reintentando con n_components=20")
        ica = ICA(
            n_components=20,
            method="infomax",
            fit_params=dict(extended=True),
            random_state=RANDOM_STATE,
            max_iter="auto",
        )
        ica.fit(raw, verbose=False)

    # 10. ICLabel
    ic_labels = label_components(raw, ica, method="iclabel")
    labels = ic_labels["labels"]
    probs  = ic_labels["y_pred_proba"]

    artefactos = [
        i for i, (lab, p) in enumerate(zip(labels, probs))
        if lab not in ("brain", "other") and p > 0.5
    ]
    ica.exclude = artefactos

    # 11. Aplicar ICA
    raw_clean = ica.apply(raw.copy(), verbose=False)

    # 12. Interpolar canales malos
    if malos:
        raw_clean.interpolate_bads(reset_bads=True, verbose=False)

    # 13. Epocado 4 s
    events = mne.make_fixed_length_events(raw_clean, duration=EPOCH_DURATION)
    epochs = mne.Epochs(
        raw_clean, events, tmin=0, tmax=EPOCH_DURATION,
        baseline=None, preload=True, verbose=False,
    )

    # 14. Rechazo por peak-to-peak
    epochs.drop_bad(reject=dict(eeg=PTP_THRESHOLD), verbose=False)

    qc = {
        "n_canales_malos": len(malos),
        "canales_malos": ",".join(malos) if malos else "",
        "n_componentes_ica": ica.n_components_,
        "n_artefactos_eliminados": len(artefactos),
        "labels_eliminados": ",".join(labels[i] for i in artefactos)
                              if artefactos else "",
        "n_epocas_finales": len(epochs),
    }
    return epochs, qc


def main():
    archivos = sorted(glob.glob(
        os.path.join(BIDS_ROOT, "sub-*", "ses-*", "eeg", "*_eeg.bdf")
    ))
    print(f"Encontrados {len(archivos)} archivos.\n")

    resumen = []
    for i, archivo in enumerate(archivos, 1):
        basename = os.path.basename(archivo).replace("_eeg.bdf", "")
        ruta_salida = os.path.join(OUTPUT_DIR, f"{basename}_epochs.fif")

        if os.path.exists(ruta_salida):
            print(f"[{i}/{len(archivos)}] {basename} — ya existe, saltando.")
            continue

        try:
            print(f"[{i}/{len(archivos)}] Procesando {basename}...")
            epochs, qc = limpiar_grabacion(archivo)
            epochs.save(ruta_salida, overwrite=True)

            qc["archivo"] = basename
            resumen.append(qc)
            print(f"    Épocas limpias: {qc['n_epocas_finales']} "
                  f"(canales malos: {qc['n_canales_malos']}, "
                  f"ICAs eliminados: {qc['n_artefactos_eliminados']})")

        except Exception as e:
            print(f"    ERROR: {e}")

    # Guardar/actualizar resumen de QC (preservando ejecuciones previas)
    ruta_csv = os.path.join(QC_DIR, "resumen_limpieza.csv")
    if resumen:
        df_nuevo = pd.DataFrame(resumen)
        if os.path.exists(ruta_csv):
            df_existente = pd.read_csv(ruta_csv)
            df_final = pd.concat([df_existente, df_nuevo],
                                 ignore_index=True)
            df_final = df_final.drop_duplicates(subset="archivo",
                                                keep="last")
        else:
            df_final = df_nuevo
        df_final.to_csv(ruta_csv, index=False)
        print(f"\nResumen QC actualizado en {ruta_csv}")
    else:
        print("\nNo se procesó ningún archivo nuevo.")


if __name__ == "__main__":
    main()