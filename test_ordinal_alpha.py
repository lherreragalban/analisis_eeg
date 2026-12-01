import mne
import numpy as np
import pandas as pd
import ordpy
import warnings
from scipy.signal import butter, sosfiltfilt
from pathlib import Path
from ebosc.BOSC import BOSC_tf

warnings.filterwarnings("ignore")

# --- CONFIGURACIÓN ---
D, TAU = 6, 1
CANALES_A_IGNORAR = ['I1', 'I2', 'Iz', 'Resp']
EPOCHS_DIR = Path("outputs/primary/epochs")
PARTIAL_DIR = Path("outputs/primary/features/parciales_por_sujeto")
DIRECTOR_CSV = Path("C:/Users/Usuario/Desktop/parkinson/ParkinsonEEG_RomanAugust2026/outputs/full/ordinal/metrics/subject_electrode_mean_metrics.csv")
PARTICIPANTS_TSV = Path("kaggle/participants.tsv")

BANDS = {
    "broadband": [1.0, 50.0],
    "delta": [1.0, 4.0],
    "theta": [4.0, 8.0],
    "alpha": [8.0, 13.0],
    "beta":  [13.0, 30.0],
    "gamma": [30.0, 50.0]
}

# --- Funciones ---
def filtrar_banda(data_3d, sfreq, low, high):
    nyq = sfreq / 2.0
    high = min(high, nyq - 1)
    sos = butter(6, [low/nyq, high/nyq], btype="band", output="sos")
    return sosfiltfilt(sos, data_3d, axis=-1)

def calcular_metricas_ordinales(signal_1d):
    if len(signal_1d) < D * 10: return {}
    try:
        probs = ordpy.ordinal_distribution(signal_1d, dx=D, taux=TAU, return_missing=True, ordered=True)[1]
        H, C = ordpy.complexity_entropy(probs, dx=D, probs=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, F = ordpy.fisher_shannon(probs, dx=D, probs=True)
        WPE = ordpy.weighted_permutation_entropy(signal_1d, dx=D, taux=TAU)
        return {"entropy": float(H), "complexity": float(C), "fisher_information": float(F), "weighted_permutation_entropy": float(WPE)}
    except Exception:
        return {}

def detectar_bouts_ebosc(signal_1d, sfreq, band_limits):
    low, high = band_limits
    center_freq = (low + high) / 2.0
    min_samples = int((3 / center_freq) * sfreq)
    try:
        freqs = np.array([center_freq])
        bosc_power, _, _ = BOSC_tf(signal_1d, freqs, sfreq, 6.0)
        bosc_power = bosc_power[0]
        threshold = np.mean(bosc_power) + 1.5 * np.std(bosc_power)
        is_bout = bosc_power > threshold
        edges = np.diff(is_bout.astype(int))
        starts = np.where(edges == 1)[0] + 1
        stops = np.where(edges == -1)[0] + 1
        if is_bout[0]: starts = np.insert(starts, 0, 0)
        if is_bout[-1]: stops = np.append(stops, len(is_bout))
        bouts = [(s, e) for s, e in zip(starts, stops) if (e - s) >= min_samples]
        return bouts, bosc_power
    except Exception:
        return [], np.zeros_like(signal_1d)

def extraer_senal_bouts(signal_1d, bouts):
    if not bouts: return np.array([])
    return np.concatenate([signal_1d[s:e] for s, e in bouts])

def extraer_senal_inter_bouts(signal_1d, bouts):
    if not bouts: return signal_1d
    mask = np.ones(len(signal_1d), dtype=bool)
    for s, e in bouts: mask[s:e] = False
    return signal_1d[mask]

def promediar_metricas(lista):
    if not lista: return {}
    keys = set()
    for d in lista: keys.update(d.keys())
    return {k: np.mean([d[k] for d in lista if k in d]) for k in keys}

# --- Main ---
def main():
    # 1. Cargar metadata
    meta = pd.read_csv(PARTICIPANTS_TSV, sep="\t")
    meta = meta.rename(columns={"participant_id": "subject_id", "GROUP": "group"})
    group_map = dict(zip(meta["subject_id"], meta["group"]))

    # 2. Elegir 10 sujetos PD (o 5 PD + 5 Control, según prefieras)
    # Aquí elegimos 10 PD para comparar con los 10 PD del director
    EXCLUDE = ["sub-001", "sub-016", "sub-048", "sub-066", "sub-084", "sub-085", "sub-095", "sub-127"]
    meta = meta[~meta["subject_id"].isin(EXCLUDE)]
    
    pd_subjects = meta[meta["group"] == "PD"]["subject_id"].head(10).tolist()
    # Si quieres 5 PD y 5 Control, cambia esto por:
    # pd_subjects = meta[meta["group"] == "PD"]["subject_id"].head(5).tolist()
    # ctrl_subjects = meta[meta["group"] == "Control"]["subject_id"].head(5).tolist()
    # sujetos = pd_subjects + ctrl_subjects
    
    sujetos = pd_subjects  # Solo PD para comparar con los PD del director
    
    print(f"Calculando métricas para {len(sujetos)} sujetos PD...")
    
    for i, subj in enumerate(sujetos, 1):
        ruta_parcial = PARTIAL_DIR / f"{subj}_metricas.csv"
        if ruta_parcial.exists():
            print(f"[{i}/{len(sujetos)}] {subj} — ya calculado, saltando.")
            continue

        archivo = EPOCHS_DIR / f"{subj}_task-Rest_eeg_epochs.fif"
        if not archivo.exists():
            print(f"[Skip] {subj} no encontrado.")
            continue
        
        group = group_map[subj]
        print(f"[{i}/{len(sujetos)}] Procesando {subj} ({group})...")
        
        try:
            epochs = mne.read_epochs(archivo, preload=True, verbose="ERROR")
            epochs.pick([ch for ch in epochs.ch_names if ch not in CANALES_A_IGNORAR])
            data = epochs.get_data()
            sfreq = epochs.info["sfreq"]
            
            resultados_sujeto = []
            
            for band, (low, high) in BANDS.items():
                data_band = data if band == "broadband" else filtrar_banda(data, sfreq, low, high)
                
                for ch_idx, ch_name in enumerate(epochs.ch_names):
                    data_band_ch = data_band[:, ch_idx, :]
                    
                    # Global
                    metricas_epocas = [calcular_metricas_ordinales(ep) for ep in data_band_ch]
                    metrics_global = promediar_metricas([m for m in metricas_epocas if m])
                    
                    # Within / Inter (eBOSC)
                    if band == "broadband":
                        metrics_within, metrics_inter = {}, {}
                    else:
                        sig_concat = data_band_ch.flatten()
                        bouts, _ = detectar_bouts_ebosc(sig_concat, sfreq, (low, high))
                        
                        if len(bouts) > 0:
                            sig_w = extraer_senal_bouts(sig_concat, bouts)
                            metrics_within = calcular_metricas_ordinales(sig_w) if len(sig_w) > D*10 else {}
                            
                            sig_i = extraer_senal_inter_bouts(sig_concat, bouts)
                            metrics_inter = calcular_metricas_ordinales(sig_i) if len(sig_i) > D*10 else {}
                        else:
                            metrics_within, metrics_inter = {}, {}
                    
                    row_dict = {
                        "subject_id": subj,
                        "band": band,
                        "electrode": ch_name,
                        "n_epochs": len(epochs)
                    }
                    if metrics_global: row_dict.update({f"global_{k}": v for k, v in metrics_global.items()})
                    if metrics_within: row_dict.update({f"within_{k}": v for k, v in metrics_within.items()})
                    if metrics_inter: row_dict.update({f"inter_{k}": v for k, v in metrics_inter.items()})
                    resultados_sujeto.append(row_dict)
            
            df_sujeto = pd.DataFrame(resultados_sujeto)
            df_sujeto.to_csv(ruta_parcial, index=False)
            print(f"    -> Guardado parcial: {ruta_parcial.name}")
            
        except Exception as e:
            print(f"    ERROR en {subj}: {e}")
    
    # 3. Consolidar y comparar con el director
    print("\nConsolidando y comparando con el director...")
    archivos_parciales = sorted(PARTIAL_DIR.glob("*_metricas.csv"))
    if not archivos_parciales:
        print("No hay parciales.")
        return
    
    dfs = [pd.read_csv(f) for f in archivos_parciales]
    df_mio = pd.concat(dfs, ignore_index=True)
    df_mio["group"] = df_mio["subject_id"].map(group_map)
    
    # Filtrar solo los sujetos que calculamos (10 PD)
    df_mio = df_mio[df_mio["subject_id"].isin(sujetos)]
    
    # Agrupar por sujeto (promedio de todos los electrodos) para broadband
    df_mio_global = df_mio[df_mio["band"] == "broadband"].copy()
    metric_cols = ["global_entropy", "global_complexity", "global_fisher_information"]
    
    # Verificar que las columnas existan
    available_cols = [c for c in metric_cols if c in df_mio_global.columns]
    if not available_cols:
        print("❌ No se encontraron métricas globales en los parciales.")
        return
    
    df_mio_subject = df_mio_global.groupby(["subject_id", "group"])[available_cols].mean().reset_index()
    
    # Cargar CSV del director
    if not DIRECTOR_CSV.exists():
        print(f"❌ No existe: {DIRECTOR_CSV}")
        return
    df_dir = pd.read_csv(DIRECTOR_CSV)
    if 'subject_id' not in df_dir.columns and 'participant_id' in df_dir.columns:
        df_dir = df_dir.rename(columns={'participant_id': 'subject_id'})
    
    # Unir por subject_id
    merged = pd.merge(df_mio_subject, df_dir, on="subject_id", suffixes=("_mio", "_dir"))
    
    if merged.empty:
        print("❌ No hay sujetos en común.")
        return
    
    print("\n=== COMPARACIÓN VALOR A VALOR (Tus datos vs Director) ===\n")
    
    # Mapeo de columnas: tus columnas tienen prefijo 'global_', las del director no
    for metrica in ["entropy", "complexity", "fisher_information"]:
        col_mio = f"global_{metrica}_mio"
        col_dir = f"{metrica}_dir" if f"{metrica}_dir" in merged.columns else f"ordinal_global_{metrica}_dir"
        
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
    main()