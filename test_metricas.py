import mne
import numpy as np
import pandas as pd
import ordpy
import warnings
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy import stats
from pathlib import Path

warnings.filterwarnings("ignore")

D, TAU = 6, 1
CANALES_A_IGNORAR = ['I1', 'I2', 'Iz', 'Resp']
EPOCHS_DIR = Path("outputs/primary/epochs")
TEST_DIR = Path("test_parciales")
TEST_DIR.mkdir(parents=True, exist_ok=True)

BANDS = {
    "broadband": [1.0, 50.0],
    "delta": [1.0, 4.0],
    "theta": [4.0, 8.0],
    "alpha": [8.0, 13.0],
    "beta":  [13.0, 30.0],
    "gamma": [30.0, 50.0]
}

# ---------------- Funciones ----------------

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

def detectar_bouts(signal_1d, sfreq, band_limits):
    try:
        analytic = hilbert(signal_1d)
        envelope = np.abs(analytic)
        threshold = np.percentile(envelope, 85)
        is_bout = envelope > threshold
        edges = np.diff(is_bout.astype(int))
        starts = np.where(edges == 1)[0] + 1
        stops = np.where(edges == -1)[0] + 1
        if is_bout[0]: starts = np.insert(starts, 0, 0)
        if is_bout[-1]: stops = np.append(stops, len(is_bout))
        min_samples = int(2 * (1 / ((band_limits[0] + band_limits[1])/2)) * sfreq)
        bouts = [(s, e) for s, e in zip(starts, stops) if (e - s) >= min_samples]
        return bouts, envelope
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

# ---------------- Main ----------------

meta = pd.read_csv("kaggle/participants.tsv", sep="\t")
meta = meta.rename(columns={"participant_id": "subject_id", "GROUP": "group"})
pd_subjects = meta[meta["group"] == "PD"]["subject_id"].head(5).tolist()
ctrl_subjects = meta[meta["group"] == "Control"]["subject_id"].head(5).tolist()
sujetos = pd_subjects + ctrl_subjects

print(f"Procesando {len(sujetos)} sujetos (5 PD, 5 Control)...\n")

for i, subj in enumerate(sujetos, 1):
    ruta_parcial = TEST_DIR / f"{subj}_metricas.csv"
    if ruta_parcial.exists():
        print(f"[{i}/{len(sujetos)}] {subj} — ya calculado, saltando.")
        continue

    archivo = EPOCHS_DIR / f"{subj}_task-Rest_eeg_epochs.fif"
    if not archivo.exists():
        print(f"[{i}/{len(sujetos)}] {subj} — no encontrado, saltando.")
        continue
    
    group = meta[meta["subject_id"] == subj]["group"].values[0]
    print(f"[{i}/{len(sujetos)}] Procesando {subj} ({group})...")
    
    try:
        epochs = mne.read_epochs(archivo, preload=True, verbose="ERROR")
        epochs.pick([ch for ch in epochs.ch_names if ch not in CANALES_A_IGNORAR])
        data = epochs.get_data()
        sfreq = epochs.info["sfreq"]
        
        resultados_sujeto = []
        
        for band, (low, high) in BANDS.items():
            data_band = data if band == "broadband" else filtrar_banda(data, sfreq, low, high)
            
            metricas_electrodos = []
            for ch_idx in range(data_band.shape[1]):
                data_band_ch = data_band[:, ch_idx, :]
                
                metricas_epocas = [calcular_metricas_ordinales(ep) for ep in data_band_ch]
                metrics_global = promediar_metricas([m for m in metricas_epocas if m])
                
                metricas_within = []
                for ep in data_band_ch:
                    b_ep, _ = detectar_bouts(ep, sfreq, (low, high))
                    sig_w = extraer_senal_bouts(ep, b_ep)
                    if len(sig_w) > D * 10:
                        metricas_within.append(calcular_metricas_ordinales(sig_w))
                metrics_within = promediar_metricas(metricas_within)
                
                metricas_inter = []
                for ep in data_band_ch:
                    b_ep, _ = detectar_bouts(ep, sfreq, (low, high))
                    sig_i = extraer_senal_inter_bouts(ep, b_ep)
                    if len(sig_i) > D * 10:
                        metricas_inter.append(calcular_metricas_ordinales(sig_i))
                metrics_inter = promediar_metricas(metricas_inter)
                
                if metrics_global:
                    row_dict = {}
                    if metrics_global: row_dict.update({f"global_{k}": v for k, v in metrics_global.items()})
                    if metrics_within: row_dict.update({f"within_{k}": v for k, v in metrics_within.items()})
                    if metrics_inter: row_dict.update({f"inter_{k}": v for k, v in metrics_inter.items()})
                    metricas_electrodos.append(row_dict)
            
            if metricas_electrodos:
                final = promediar_metricas(metricas_electrodos)
                resultados_sujeto.append({"subject_id": subj, "group": group, "band": band, **final})
        
        df_sujeto = pd.DataFrame(resultados_sujeto)
        df_sujeto.to_csv(ruta_parcial, index=False)
        print(f"    -> Guardado parcial: {ruta_parcial.name}")
        
    except Exception as e:
        print(f"    ERROR en {subj}: {e}")

# Consolidar todos los parciales
print("\nConsolidando resultados...")
parciales = sorted(TEST_DIR.glob("*_metricas.csv"))
if parciales:
    df_final = pd.concat([pd.read_csv(f) for f in parciales], ignore_index=True)
    
    print("\n=== COMPARACIÓN DE GRUPOS (5 PD vs 5 Control) ===\n")
    for band in BANDS.keys():
        print(f"--- Banda: {band.upper()} ---")
        df_band = df_final[df_final["band"] == band]
        
        for prefix in ["global", "within", "inter"]:
            print(f"  [{prefix.upper()}]")
            for metric in ["entropy", "complexity", "fisher_information", "weighted_permutation_entropy"]:
                col = f"{prefix}_{metric}"
                if col not in df_band.columns: continue
                
                pd_vals = df_band[df_band["group"] == "PD"][col].dropna().values
                ctrl_vals = df_band[df_band["group"] == "Control"][col].dropna().values
                
                if len(pd_vals) >= 3 and len(ctrl_vals) >= 3:
                    _, p_val = stats.ttest_ind(pd_vals, ctrl_vals, equal_var=False)
                    mean_pd = np.mean(pd_vals)
                    mean_ctrl = np.mean(ctrl_vals)
                    sig = "*" if p_val < 0.05 else ""
                    print(f"    {metric.ljust(30)}: PD={mean_pd:.4f}, Control={mean_ctrl:.4f}, p={p_val:.4f} {sig}")
        print()
else:
    print("No se encontraron parciales.")