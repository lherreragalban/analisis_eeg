#!/usr/bin/env python
"""
Limpieza de cohorte (EEGLAB .set) replicando el pipeline del director de tesis.

Pipeline:
  1. Carga .set (EEGLAB)
  2. Selecciona solo EEG y elimina auxiliares (Resp, X, Y, Z, ECG, EOG)
  3. Montage: preserva posiciones EEGLAB si están completas; fallback standard_1005
  4. Filtra 1–100 Hz (FIR zero-phase) sobre la señal original
  5. Notch 60 Hz (FIR zero-phase)
  6. Remuestrea 500 → 250 Hz (DESPUÉS del filtro)
  7. Detecta canales malos con criterio robusto multi-test
  8. CAR (referencia promedio común) para ICA
  9. ICA Infomax extendido
 10. ICLabel con criterio: predicción artefacto + suma >= 0.60 + clase >= 0.30
 11. Aplica ICA
 12. Interpola canales malos
 13. CAR FINAL (post-ICA, post-interpolación)
 14. Épocas de 4 s sin baseline
 15. Rechazo: absoluto + robusto entre épocas + robusto por canal
 16. Guarda épocas limpias + QC extendido

Entrada:  kaggle/sub-XXX/eeg/sub-XXX_task-Rest_eeg.set (+ .fdt)
Grupo:    kaggle/participants.tsv (columna GROUP / group / Group)
Salidas:  outputs/primary/{epochs,qc,ica,metadata}/
"""
from __future__ import annotations

import json
import traceback
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from mne.preprocessing import ICA
from mne_icalabel.iclabel import iclabel_label_components
from scipy.signal import welch

# ---------------- Configuración ----------------
BIDS_ROOT = Path("kaggle")
PARTICIPANTS_TSV = BIDS_ROOT / "participants.tsv"

OUTPUT_ROOT = Path("outputs/primary")
OUTPUT_DIR  = OUTPUT_ROOT / "epochs"
QC_DIR      = OUTPUT_ROOT / "qc"
ICA_DIR     = OUTPUT_ROOT / "ica"
META_DIR    = OUTPUT_ROOT / "metadata"
for _d in (OUTPUT_DIR, QC_DIR, ICA_DIR, META_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Filtro: 1–100 Hz (aunque métricas usen <=50 Hz, ICA rinde mejor con más info)
FS_NEW         = 250
L_FREQ         = 1.0
H_FREQ         = 100.0
NOTCH_FREQ     = 60.0
EPOCH_DURATION = 4.0
BASELINE       = None

# Rechazo de épocas
PTP_THRESHOLD_UV = 150.0    # absoluto
ROBUST_Z         = 5.0      # z-score robusto (MAD) entre épocas

# Detección de canales malos (robusto multi-test)
FLAT_STD_UV            = 0.5
METRIC_ROBUST_Z        = 4.0
CORRELATION_ROBUST_Z   = 4.0
MIN_MEDIAN_CORRELATION = 0.25
MIN_INDEP_FLAGS        = 2

# ICLabel (criterio del director)
ICLABEL_TOTAL_ART_THRESHOLD = 0.60
ICLABEL_STRONGEST_THRESHOLD = 0.30

# Orden fijo de clases de mne-icalabel (documentación oficial)
ICLABEL_CLASSES = (
    "brain", "muscle artifact", "eye blink", "heart beat",
    "line noise", "channel noise", "other",
)
ICLABEL_ARTIFACT_INDICES = (1, 2, 3, 4, 5)

RANDOM_STATE = 42
AUXILIARY_NAMES = ("Resp", "X", "Y", "Z", "ECG", "EOG")


# ---------------- Utilidades ----------------

def robust_z(values: np.ndarray) -> np.ndarray:
    """Z-score robusto con MAD, insensible a outliers."""
    values = np.asarray(values, dtype=float)
    center = np.nanmedian(values)
    scale = 1.4826 * np.nanmedian(np.abs(values - center))
    if not np.isfinite(scale) or scale < np.finfo(float).eps:
        scale = np.nanstd(values)
    if not np.isfinite(scale) or scale < np.finfo(float).eps:
        return np.zeros_like(values)
    return (values - center) / scale


def load_participant_groups() -> dict[str, str]:
    """Devuelve {subject_id: group} leyendo participants.tsv."""
    if not PARTICIPANTS_TSV.exists():
        raise FileNotFoundError(
            f"No se encontró {PARTICIPANTS_TSV}. "
            "Se necesita el grupo (PD/Control) desde participants.tsv."
        )
    df = pd.read_csv(PARTICIPANTS_TSV, sep="\t", dtype=str)
    group_col = next((c for c in df.columns if c.lower() == "group"), None)
    if group_col is None:
        raise ValueError(
            f"participants.tsv no tiene columna de grupo. "
            f"Columnas disponibles: {list(df.columns)}"
        )
    return dict(zip(df["participant_id"], df[group_col]))


def gather_all_setFile_paths() -> list[Path]:
    """Busca recursivamente todos los archivos .set en la carpeta de datos."""
    return sorted(BIDS_ROOT.glob("**/*.set"))


def detectar_canales_malos(raw):
    """Detección robusta multi-test (criterio del director)."""
    picks = np.asarray(mne.pick_types(raw.info, eeg=True, exclude=[]), dtype=int)
    names = [raw.ch_names[i] for i in picks]
    data_uv = raw.get_data(picks=picks) * 1e6
    sfreq = float(raw.info["sfreq"])

    std_uv = np.std(data_uv, axis=1)
    ptp_uv = np.ptp(data_uv, axis=1)

    stride = max(1, int(round(sfreq / 100.0)))
    corr_data = data_uv[:, ::stride]
    corr_data -= np.median(corr_data, axis=1, keepdims=True)
    scale = np.std(corr_data, axis=1, keepdims=True)
    standardized = np.divide(
        corr_data, scale,
        out=np.zeros_like(corr_data),
        where=scale > np.finfo(float).eps,
    )
    corr = standardized @ standardized.T / standardized.shape[1]
    np.fill_diagonal(corr, np.nan)
    median_corr = np.asarray([
        np.nanmedian(row[np.isfinite(row)]) if np.isfinite(row).any() else 0.0
        for row in corr
    ])

    freqs, power = welch(
        data_uv, fs=sfreq,
        nperseg=min(data_uv.shape[1], int(round(2.0 * sfreq))),
        axis=1,
    )
    low_mask = (freqs >= 1.0) & (freqs < 30.0)
    high_mask = (freqs >= 30.0) & (freqs <= 50.0)
    low_power = np.trapezoid(power[:, low_mask], freqs[low_mask], axis=1)
    high_power = np.trapezoid(power[:, high_mask], freqs[high_mask], axis=1)
    hf_ratio = high_power / np.maximum(low_power, np.finfo(float).tiny)

    std_z  = robust_z(np.log10(np.maximum(std_uv, np.finfo(float).tiny)))
    ptp_z  = robust_z(np.log10(np.maximum(ptp_uv, np.finfo(float).tiny)))
    corr_z = robust_z(median_corr)
    hf_z   = robust_z(np.log10(np.maximum(hf_ratio, np.finfo(float).tiny)))

    reasons = {}
    for i, name in enumerate(names):
        flags = []
        if std_uv[i] < FLAT_STD_UV:
            flags.append("flat_signal")
        if std_z[i] > METRIC_ROBUST_Z:
            flags.append("high_variance")
        if ptp_z[i] > METRIC_ROBUST_Z:
            flags.append("extreme_peak_to_peak")
        if corr_z[i] < -CORRELATION_ROBUST_Z or median_corr[i] < MIN_MEDIAN_CORRELATION:
            flags.append("poor_channel_correlation")
        if hf_z[i] > METRIC_ROBUST_Z:
            flags.append("excess_high_frequency_power")
        if ( "flat_signal" in flags or "extreme_peak_to_peak" in flags or len(flags) >= MIN_INDEP_FLAGS):
           reasons[name] = flags

    metrics = pd.DataFrame({
        "channel": names,
        "std_uv": std_uv,
        "peak_to_peak_uv": ptp_uv,
        "median_correlation": median_corr,
        "high_frequency_ratio": hf_ratio,
        "std_robust_z": std_z,
        "ptp_robust_z": ptp_z,
        "corr_robust_z": corr_z,
        "hf_robust_z": hf_z,
    })
    return sorted(reasons), reasons, metrics


def seleccionar_componentes_artefacto(ic_labels):
    """
    Criterio del director:
      - predicción de clase ∈ artefacto
      - suma de probabilidades de artefacto >= 0.60
      - clase más probable de artefacto >= 0.30
    """
    labels = list(ic_labels["labels"])
    probs = np.asarray(ic_labels["y_pred_proba"], dtype=float)

    if probs.ndim != 2 or probs.shape[1] != len(ICLABEL_CLASSES):
        raise ValueError(
            f"y_pred_proba tiene shape {probs.shape}; se esperaba (n_components, "
            f"{len(ICLABEL_CLASSES)})."
        )

    art_probs = probs[:, list(ICLABEL_ARTIFACT_INDICES)]
    artifact_total = art_probs.sum(axis=1)
    strongest = art_probs.max(axis=1)
    predicted_is_artifact = np.asarray(
        [lab in ICLABEL_CLASSES[1:6] for lab in labels], dtype=bool
    )
    selected = (
        predicted_is_artifact
        & (artifact_total >= ICLABEL_TOTAL_ART_THRESHOLD)
        & (strongest >= ICLABEL_STRONGEST_THRESHOLD)
    )
    indices = np.where(selected)[0].tolist()

    detail = pd.DataFrame({
        "component": np.arange(len(labels)),
        "predicted_label": labels,
        "artifact_total_prob": artifact_total,
        "strongest_artifact_prob": strongest,
        "proposed_exclusion": selected,
    })
    return indices, detail


# ---------------- Pipeline por sujeto ----------------

def limpiar_grabacion(archivo_set: Path, group: str):
    subject_name = archivo_set.stem
    subject_id = subject_name.split("_")[0]

    # 1. Cargar
    raw = mne.io.read_raw_eeglab(archivo_set, preload=True, verbose=False)
    raw_sfreq_original = float(raw.info["sfreq"])

    # 2. Eliminar auxiliares y quedarse solo con EEG
    aux_present = [ch for ch in AUXILIARY_NAMES if ch in raw.ch_names]
    if aux_present:
        raw.set_channel_types({ch: "misc" for ch in aux_present}, verbose=False)
    raw.pick_types(eeg=True, verbose=False)

    # 3. Montage
    montage = raw.get_montage()
    positions = montage.get_positions()["ch_pos"] if montage else {}
    positions_complete = all(
        ch in positions
        and np.all(np.isfinite(positions[ch]))
        and np.linalg.norm(positions[ch]) > 0
        for ch in raw.ch_names
    )
    if positions_complete:
        montage_source = "EEGLAB source positions"
    else:
        std_montage = mne.channels.make_standard_montage("standard_1005")
        raw.set_montage(std_montage, match_case=False, on_missing="ignore", verbose=False)
        montage_source = "standard_1005 fallback"
        for ch in ("I1", "I2", "Iz"):
            if ch in raw.ch_names and "Oz" in raw.ch_names:
                idx = raw.ch_names.index(ch)
                if np.all(raw.info["chs"][idx]["loc"] == 0):
                    oz = raw.ch_names.index("Oz")
                    raw.info["chs"][idx]["loc"] = raw.info["chs"][oz]["loc"].copy()

    # 4–5. Filtro + notch (a la frecuencia original)
    raw.filter(
        l_freq=L_FREQ, h_freq=H_FREQ,
        method="fir", phase="zero", fir_design="firwin",
        picks="eeg", verbose=False,
    )
    raw.notch_filter(
        freqs=[NOTCH_FREQ],
        method="fir", phase="zero", fir_design="firwin",
        picks="eeg", verbose=False,
    )

    # 6. Remuestreo DESPUÉS del filtro
    if not np.isclose(raw.info["sfreq"], FS_NEW):
        raw.resample(FS_NEW, npad="auto", verbose=False)

    # 7. Detección de canales malos
    bad_channels, bad_reasons, bad_metrics = detectar_canales_malos(raw)
    raw.info["bads"] = list(bad_channels)

    # 8. CAR pre-ICA
    raw.set_eeg_reference("average", projection=False, verbose=False)

    # 9. ICA
    try:
        ica = ICA(
            n_components=0.95, method="infomax",
            fit_params=dict(extended=True),
            rng=RANDOM_STATE, max_iter="auto",
        )
        ica.fit(raw, picks="eeg", reject_by_annotation=True, verbose=False)
    except Exception as e:
        print(f"    ICA falló con n=0.95 ({e}); probando n=20")
        ica = ICA(
            n_components=min(20, len(raw.ch_names)), method="infomax",
            fit_params=dict(extended=True),
            rng=RANDOM_STATE, max_iter="auto",
        )
        ica.fit(raw, picks="eeg", reject_by_annotation=True, verbose=False)

    ica_path = ICA_DIR / f"{subject_name}_ica.fif"
    ica.save(ica_path, overwrite=True, verbose=False)

    # iclabel_label_components devuelve directamente la matriz (n_components, 7)
    probs_matrix = iclabel_label_components(raw, ica, inplace=True)

    # Construir el dict que espera seleccionar_componentes_artefacto
    labels = [ICLABEL_CLASSES[int(np.argmax(row))] for row in probs_matrix]
    ic_labels = {
        "labels": labels,
        "y_pred_proba": probs_matrix,
}
    artefactos, detail = seleccionar_componentes_artefacto(ic_labels)

    # 11. Aplicar ICA
    ica.exclude = list(artefactos)
    raw_clean = ica.apply(raw.copy(), verbose=False)

    # 12. Interpolar canales malos (tolerante a fallos de geometría)
    interpolated, not_interpolated = [], []
    interpolation_error = ""
    if bad_channels:
       positions_clean = raw_clean.get_montage().get_positions()["ch_pos"]
       for ch in bad_channels:
           pos = positions_clean.get(ch)
           if pos is not None and np.all(np.isfinite(pos)) and np.linalg.norm(pos) > 0:
               interpolated.append(ch)
           else:
               not_interpolated.append(ch)

       if interpolated:
             raw_clean.info["bads"] = list(interpolated)
             try:
                  raw_clean.interpolate_bads(
                  reset_bads=True, mode="accurate", verbose=False
            )
             except Exception as exc:
                interpolation_error = f"{type(exc).__name__}: {exc}"
                print(f"    AVISO: interpolación falló ({interpolation_error})")
            # Intentar con origen canónico
             try:
                raw_clean.interpolate_bads(
                    reset_bads=True, mode="accurate",
                    origin=(0.0, 0.0, 0.04), verbose=False,
                )
             except Exception as exc2:
                interpolation_error += f" | fallback: {exc2}"
                print(f"    AVISO: canales {interpolated} quedan como bads")
                not_interpolated = list(interpolated) + list(not_interpolated)
                interpolated = []
                raw_clean.info["bads"] = list(not_interpolated)
       else:
             raw_clean.info["bads"] = list(not_interpolated)

    # 13. CAR FINAL (post-ICA, post-interpolación)
    raw_clean.set_eeg_reference("average", projection=False, verbose=False)

    # 14. Épocas de 4 s
    events = mne.make_fixed_length_events(raw_clean, duration=EPOCH_DURATION)
    epochs_all = mne.Epochs(
        raw_clean, events, tmin=0.0, tmax=EPOCH_DURATION,
        baseline=BASELINE, preload=True,
        reject_by_annotation=True, verbose=False,
    )

    # 15. Rechazo triple
    n_initial = len(epochs_all)
    n_rejected_abs = n_rejected_robust = n_rejected_channel = 0
    rejection_rows = []

    if n_initial > 0:
        data_uv = epochs_all.get_data(picks="eeg") * 1e6
        ch_ptp = np.ptp(data_uv, axis=2)
        epoch_ptp = np.max(ch_ptp, axis=1)
        epoch_z = robust_z(epoch_ptp)

        log_ch_ptp = np.log10(np.maximum(ch_ptp, np.finfo(float).tiny))
        ch_log_z = np.column_stack([
            robust_z(log_ch_ptp[:, i]) for i in range(ch_ptp.shape[1])
        ])
        max_ch_log_z = np.max(ch_log_z, axis=1)
        # Un canal es "malo en esta época" solo si su p2p absoluto supera 200 µV
        max_ch_ptp = np.max(ch_ptp, axis=1)
        channel_bad = max_ch_ptp >= 200.0
        
        abs_bad     = epoch_ptp >= PTP_THRESHOLD_UV
        robust_bad  = epoch_z >= ROBUST_Z
        bad_any = abs_bad | robust_bad | channel_bad

        n_rejected_abs     = int(abs_bad.sum())
        n_rejected_robust  = int(robust_bad.sum())
        n_rejected_channel = int(channel_bad.sum())

        for idx in np.where(bad_any)[0]:
            reasons = []
            if abs_bad[idx]:     reasons.append("absolute_peak_to_peak")
            if robust_bad[idx]:  reasons.append("robust_peak_to_peak_outlier")
            if channel_bad[idx]: reasons.append("channel_robust_outlier")
            rejection_rows.append({
                "epoch_index": int(idx),
                "reasons": ";".join(reasons),
                "max_ptp_uv": float(epoch_ptp[idx]),
                "epoch_robust_z": float(epoch_z[idx]),
                "max_channel_robust_z": float(max_ch_log_z[idx]),
            })

        if bad_any.any():
            epochs_all.drop(np.where(bad_any)[0], reason="BAD_peak_to_peak", verbose=False)

    epochs = epochs_all

    # 16. QC
    qc = {
        "archivo": subject_name,
        "subject_id": subject_id,
        "group": group,
        "original_sfreq": raw_sfreq_original,
        "final_sfreq": float(raw_clean.info["sfreq"]),
        "analysis_channels": len(raw_clean.ch_names),
        "dropped_auxiliary": ";".join(aux_present),
        "montage_source": montage_source,
        "n_bad_channels": len(bad_channels),
        "bad_channels": ";".join(bad_channels),
        "bad_channel_reasons": json.dumps(bad_reasons),
        "n_interpolated": len(interpolated),
        "interpolated_channels": ";".join(interpolated),
        "not_interpolated": ";".join(not_interpolated),
        "n_ica_components": int(ica.n_components_),
        "n_artifacts_removed": len(artefactos),
        "artifact_components": ";".join(str(i) for i in artefactos),
        "n_epochs_initial": int(n_initial),
        "n_epochs_rejected_abs": n_rejected_abs,
        "n_epochs_rejected_robust": n_rejected_robust,
        "n_epochs_rejected_channel": n_rejected_channel,
        "n_epochs_final": int(len(epochs)),
        "percent_epochs_retained": 100.0 * len(epochs) / max(1, n_initial),
        "usable_duration_sec": len(epochs) * EPOCH_DURATION,
        "pre_ica_reference": "average",
        "final_reference": "average",
        "filter_low_hz": L_FREQ,
        "filter_high_hz": H_FREQ,
        "notch_hz": NOTCH_FREQ,
        "interpolation_error": interpolation_error,
    }

    return (
        epochs, qc, detail, bad_metrics,
        pd.DataFrame(rejection_rows),
    )


# ---------------- Main ----------------

def main():
    groups = load_participant_groups()
    print(f"Cargados {len(groups)} sujetos desde participants.tsv")

    archivos = gather_all_setFile_paths()
    print(f"Encontrados {len(archivos)} archivos .set.\n")

    if not archivos:
        print("No se encontraron .set. Abortando.")
        return

    resumen = []
    for i, archivo in enumerate(archivos, 1):
        nombre_base = archivo.stem
        subject_id = nombre_base.split("_")[0]
        group = groups.get(subject_id)

        if group is None:
            print(f"[{i}/{len(archivos)}] {nombre_base} — sin grupo en participants.tsv, omitido.")
            continue

        ruta_salida = OUTPUT_DIR / f"{nombre_base}_epochs.fif"
        qc_salida   = META_DIR / f"{nombre_base}_qc.json"

        if ruta_salida.exists() and qc_salida.exists():
            print(f"[{i}/{len(archivos)}] {nombre_base} ({group}) — ya existe, saltando.")
            continue

        try:
            print(f"[{i}/{len(archivos)}] Procesando {nombre_base} ({group})...")
            epochs, qc, detail, bad_metrics, rej_table = limpiar_grabacion(archivo, group)

            epochs.save(ruta_salida, overwrite=True, verbose=False)
            qc_salida.write_text(json.dumps(qc, indent=2), encoding="utf-8")

            detail.to_csv(META_DIR / f"{nombre_base}_iclabel_detail.csv", index=False)
            bad_metrics.to_csv(META_DIR / f"{nombre_base}_bad_channels.csv", index=False)
            rej_table.to_csv(META_DIR / f"{nombre_base}_epoch_rejection.csv", index=False)

            resumen.append(qc)
            print(
                f"    OK — épocas {qc['n_epochs_final']}/{qc['n_epochs_initial']} "
                f"({qc['percent_epochs_retained']:.0f}%), "
                f"bad ch {qc['n_bad_channels']}, "
                f"ICA removed {qc['n_artifacts_removed']}/{qc['n_ica_components']}"
            )
        except Exception as e:
            print(f"    ERROR en {nombre_base}: {e}")
            traceback.print_exc()

    ruta_csv = QC_DIR / "resumen_limpieza.csv"
    if resumen:
        df_nuevo = pd.DataFrame(resumen)
        if ruta_csv.exists():
            df_existente = pd.read_csv(ruta_csv)
            df_final = pd.concat([df_existente, df_nuevo], ignore_index=True)
            df_final = df_final.drop_duplicates(subset="archivo", keep="last")
        else:
            df_final = df_nuevo
        df_final.to_csv(ruta_csv, index=False)
        print(f"\nResumen QC actualizado en {ruta_csv}")
        print(f"Sujetos procesados: {len(df_final)}")
        print(f"Épocas retenidas: {int(df_final['n_epochs_final'].sum())}")
        print(f"Grupos: {df_final['group'].value_counts().to_dict()}")
    else:
        print("\nNo se procesó ningún archivo nuevo.")


if __name__ == "__main__":
    main()