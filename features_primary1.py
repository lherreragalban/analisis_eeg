#!/usr/bin/env python
"""
Módulo 2: Cálculo de las 4 métricas principales (Entropía, Complejidad, Fisher, WPE)
para señal global, ráfagas (bouts), dentro y fuera de ráfagas.
Guarda un CSV parcial por sujeto para ser reanudable.
"""
import glob
import warnings
import numpy as np
import pandas as pd
import mne
import ordpy
from scipy.signal import butter, sosfiltfilt, hilbert
from pathlib import Path

# ---------------- Configuración ----------------
EPOCHS_DIR = Path("outputs/primary/epochs")
FEATURES_DIR = Path("outputs/primary/features")
PARTIAL_DIR = FEATURES_DIR / "parciales_por_sujeto"
PARTIAL_DIR.mkdir(parents=True, exist_ok=True)

BANDS = {
    "broadband": [1.0, 50.0],
    "delta": [1.0, 4.0],
    "theta": [4.0, 8.0],
    "alpha": [8.0, 13.0],
    "beta":  [13.0, 30.0],
    "gamma": [30.0, 50.0]
}
CANALES_A_IGNORAR = ['I1', 'I2', 'Iz', 'Resp']
D = 6
TAU = 1

warnings.filterwarnings("ignore")

# ---------------- Funciones ----------------

def filtrar_banda(data_3d, sfreq, low, high):
    """Filtro Butterworth de orden 6 (caída más empinada)."""
    nyq = sfreq / 2.0
    high = min(high, nyq - 1)
    sos = butter(6, [low/nyq, high/nyq], btype="band", output="sos")
    return sosfiltfilt(sos, data_3d, axis=-1)

def calcular_metricas_ordinales(signal_1d):
    """
    Calcula H, C, F, WPE. Config 3: return_missing=True, ordered=True, sin normalizar.
    """
    if len(signal_1d) < D * 10:
        return {}
    
    try:
        # Distribución de patrones (como el director)
        probs = ordpy.ordinal_distribution(
            signal_1d, dx=D, taux=TAU, return_missing=True, ordered=True
        )[1]
        
        # Shannon H, C
        H, C = ordpy.complexity_entropy(probs, dx=D, probs=True)
        
        # Fisher F
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, F = ordpy.fisher_shannon(probs, dx=D, probs=True)
        
        # WPE (sobre la señal)
        WPE = ordpy.weighted_permutation_entropy(signal_1d, dx=D, taux=TAU)
        
        return {
            "entropy": float(H),
            "complexity": float(C),
            "fisher_information": float(F),
            "weighted_permutation_entropy": float(WPE)
        }
    except Exception:
        return {}

def detectar_bouts(signal_1d, sfreq, band_limits):
    """Detecta bouts usando la envolvente de Hilbert (percentil 95)."""
    try:
        analytic_signal = hilbert(signal_1d)
        envelope = np.abs(analytic_signal)
        threshold = np.percentile(envelope, 95)
        is_bout = envelope > threshold
        
        edges = np.diff(is_bout.astype(int))
        starts = np.where(edges == 1)[0] + 1
        stops = np.where(edges == -1)[0] + 1
        
        if is_bout[0]: starts = np.insert(starts, 0, 0)
        if is_bout[-1]: stops = np.append(stops, len(is_bout))
        
        # Filtrar por duración mínima (3 ciclos)
        min_samples = int(3 * (1 / ((band_limits[0] + band_limits[1])/2)) * sfreq)
        
        bouts = []
        for s, e in zip(starts, stops):
            if (e - s) >= min_samples:
                bouts.append((s, e))
                
        return bouts, envelope
    except Exception:
        return [], np.zeros_like(signal_1d)

def extraer_senal_bouts(signal_1d, bouts):
    if not bouts: return np.array([])
    return np.concatenate([signal_1d[s:e] for s, e in bouts])

def extraer_senal_inter_bouts(signal_1d, bouts):
    if not bouts: return signal_1d
    mask = np.ones(len(signal_1d), dtype=bool)
    for s, e in bouts:
        mask[s:e] = False
    return signal_1d[mask]

def promediar_metricas(lista_metricas):
    """Toma una lista de diccionarios de métricas y promedia cada clave."""
    if not lista_metricas: return {}
    keys = lista_metricas[0].keys()
    return {k: np.mean([m[k] for m in lista_metricas if m]) for k in keys}

def main():
    archivos = sorted(glob.glob(str(EPOCHS_DIR / "*_epochs.fif")))
    print(f"Encontrados {len(archivos)} archivos de épocas.")

    for i, archivo in enumerate(archivos, 1):
        nombre = Path(archivo).stem.replace("_epochs", "")
        subject_id = nombre.split("_")[0]
        ruta_parcial = PARTIAL_DIR / f"{subject_id}_metricas.csv"
        
        if ruta_parcial.exists():
            print(f"[{i}/{len(archivos)}] {subject_id} — ya calculado, saltando.")
            continue
            
        print(f"[{i}/{len(archivos)}] Calculando métricas para {subject_id}...")
        
        try:
            epochs = mne.read_epochs(archivo, preload=True, verbose=False)
            canales_validos = [ch for ch in epochs.ch_names if ch not in CANALES_A_IGNORAR]
            epochs_clean = epochs.copy().pick(canales_validos)
            
            data = epochs_clean.get_data()
            sfreq = epochs_clean.info["sfreq"]
            
            resultados_sujeto = []
            
            for band, (low, high) in BANDS.items():
                data_filt = filtrar_banda(data, sfreq, low, high)
                
                for ch_idx, ch_name in enumerate(epochs_clean.ch_names):
                    data_band_ch = data_filt[:, ch_idx, :]  # (n_epochs, n_times)
                    
                    # --- 1. MÉTRICAS GLOBALES (por época y promedio) ---
                    metricas_epocas = [calcular_metricas_ordinales(ep) for ep in data_band_ch]
                    metrics_global = promediar_metricas([m for m in metricas_epocas if m])
                    
                    # --- 2. RÁFAGAS (Bouts) ---
                    sig_concat = data_band_ch.flatten()
                    bouts, envelope = detectar_bouts(sig_concat, sfreq, (low, high))
                    
                    n_bouts = len(bouts)
                    total_duration = len(sig_concat) / sfreq
                    bout_durations = [(e - s) / sfreq for s, e in bouts]
                    
                    metricas_bouts = {
                        "n_bouts": n_bouts,
                        "bouts_per_minute": (n_bouts / total_duration) * 60 if total_duration > 0 else 0,
                        "oscillatory_occupancy": sum(bout_durations) / total_duration if total_duration > 0 else 0,
                        "bout_duration_mean_s": np.mean(bout_durations) if n_bouts > 0 else 0,
                        "bout_amplitude_mean": np.mean([np.mean(envelope[s:e]) for s, e in bouts]) if n_bouts > 0 else 0,
                        "cycles_per_bout": np.mean([(e-s)/sfreq * ((low+high)/2) for s, e in bouts]) if n_bouts > 0 else 0
                    }
                    
                    # --- 3. MÉTRICAS WITHIN BOUT (por época) ---
                    metricas_within_epocas = []
                    for ep in data_band_ch:
                        b_ep, _ = detectar_bouts(ep, sfreq, (low, high))
                        sig_w = extraer_senal_bouts(ep, b_ep)
                        if len(sig_w) > D * 10:
                            metricas_within_epocas.append(calcular_metricas_ordinales(sig_w))
                    metrics_within = promediar_metricas(metricas_within_epocas)
                    metrics_within = {f"within_bout_{k}": v for k, v in metrics_within.items()}
                    
                    # --- 4. MÉTRICAS INTER BOUT (por época) ---
                    metricas_inter_epocas = []
                    for ep in data_band_ch:
                        b_ep, _ = detectar_bouts(ep, sfreq, (low, high))
                        sig_i = extraer_senal_inter_bouts(ep, b_ep)
                        if len(sig_i) > D * 10:
                            metricas_inter_epocas.append(calcular_metricas_ordinales(sig_i))
                    metrics_inter = promediar_metricas(metricas_inter_epocas)
                    metrics_inter = {f"inter_bout_{k}": v for k, v in metrics_inter.items()}
                    
                    row = {
                        "subject_id": subject_id,
                        "band": band,
                        "electrode": ch_name,
                        "n_epochs": len(epochs_clean),
                        **metrics_global,
                        **metricas_bouts,
                        **metrics_within,
                        **metrics_inter
                    }
                    resultados_sujeto.append(row)
            
            df_sujeto = pd.DataFrame(resultados_sujeto)
            df_sujeto.to_csv(ruta_parcial, index=False)
            print(f"    -> Guardado parcial: {ruta_parcial.name}")
            
        except Exception as e:
            print(f"    ERROR en {subject_id}: {e}")

    print("\nConsolidando CSVs...")
    archivos_parciales = sorted(glob.glob(str(PARTIAL_DIR / "*_metricas.csv")))
    
    if len(archivos_parciales) > 0:
        dfs = [pd.read_csv(f) for f in archivos_parciales]
        df_electrode = pd.concat(dfs, ignore_index=True)
        
        # 1. electrode_metrics.csv
        meta = pd.read_csv("kaggle/participants.tsv", sep="\t")
        meta = meta.rename(columns={"participant_id": "subject_id", "GROUP": "group"})
        df_electrode = pd.merge(df_electrode, meta[["subject_id", "group"]], on="subject_id", how="left")
        df_electrode.to_csv(FEATURES_DIR / "electrode_metrics.csv", index=False)
        
        # 2. subject_metrics.csv
        numeric_cols = df_electrode.select_dtypes(include=[np.number]).columns.tolist()
        if "n_epochs" in numeric_cols: numeric_cols.remove("n_epochs")
        
        agg_dict = {col: "mean" for col in numeric_cols}
        agg_dict["electrode"] = "count"
        
        df_subject = df_electrode.groupby(["subject_id", "group", "band"]).agg(agg_dict).reset_index()
        df_subject = df_subject.rename(columns={"electrode": "n_electrodes"})
        df_subject["n_epochs"] = df_electrode.groupby(["subject_id", "band"])["n_epochs"].first().values
        df_subject.to_csv(FEATURES_DIR / "subject_metrics.csv", index=False)

        # 3. subject_metrics_global.csv
        df_global = df_electrode.groupby(["subject_id", "group"]).agg(agg_dict).reset_index()
        df_global = df_global.rename(columns={"electrode": "n_electrodes"})
        df_global["n_epochs"] = df_electrode.groupby("subject_id")["n_epochs"].first().values
        df_global.to_csv(FEATURES_DIR / "subject_metrics_global.csv", index=False)
        
        print(f"✅ Consolidado. Filas: electrode={len(df_electrode)}, subject={len(df_subject)}, global={len(df_global)}")

if __name__ == "__main__":
    main()