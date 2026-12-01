import mne
import numpy as np
import pandas as pd
import ordpy
import warnings
from scipy.signal import butter, sosfiltfilt, hilbert
from pathlib import Path

warnings.filterwarnings("ignore")

D, TAU = 6, 1
EPOCHS_DIR = Path("outputs/primary/epochs")
SUJETO = "sub-012"
CANALES_A_IGNORAR = ['I1', 'I2', 'Iz', 'Resp']

# ---------------- Funciones copiadas de features_primary.py ----------------

def filtrar_banda(data_3d, sfreq, low, high):
    nyq = sfreq / 2.0
    high = min(high, nyq - 1)
    sos = butter(6, [low/nyq, high/nyq], btype="band", output="sos")
    return sosfiltfilt(sos, data_3d, axis=-1)

def calcular_metricas_ordinales(signal_1d):
    if len(signal_1d) < D * 10:
        return {}
    try:
        probs = ordpy.ordinal_distribution(
            signal_1d, dx=D, taux=TAU, return_missing=True, ordered=True
        )[1]
        
        H, C = ordpy.complexity_entropy(probs, dx=D, probs=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, F = ordpy.fisher_shannon(probs, dx=D, probs=True)
        
        WPE = ordpy.weighted_permutation_entropy(signal_1d, dx=D, taux=TAU)
        
        return {
            "entropy": float(H), "complexity": float(C),
            "fisher_information": float(F), "weighted_permutation_entropy": float(WPE)
        }
    except Exception:
        return {}

def detectar_bouts(signal_1d, sfreq, band_limits):
    try:
        analytic_signal = hilbert(signal_1d)
        envelope = np.abs(analytic_signal)
        threshold = np.percentile(envelope, 85)  # Percentil 85 (corregido)
        is_bout = envelope > threshold
        
        edges = np.diff(is_bout.astype(int))
        starts = np.where(edges == 1)[0] + 1
        stops = np.where(edges == -1)[0] + 1
        
        if is_bout[0]: starts = np.insert(starts, 0, 0)
        if is_bout[-1]: stops = np.append(stops, len(is_bout))
        
        # Mínimo 2 ciclos
        min_samples = int(2 * (1 / ((band_limits[0] + band_limits[1])/2)) * sfreq)
        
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

def promediar_metricas(lista_metricas):
    if not lista_metricas: return {}
    keys = lista_metricas[0].keys()
    return {k: np.mean([m[k] for m in lista_metricas if m]) for k in keys}

# ---------------- Prueba ----------------

print(f"Cargando {SUJETO}...")
epochs = mne.read_epochs(EPOCHS_DIR / f"{SUJETO}_task-Rest_eeg_epochs.fif", preload=True, verbose="ERROR")
epochs.pick([ch for ch in epochs.ch_names if ch not in CANALES_A_IGNORAR])
data = epochs.get_data()
sfreq = epochs.info["sfreq"]

data_filt = filtrar_banda(data, sfreq, 8.0, 13.0)  # Alpha
data_band_ch = data_filt[:, 0, :]  # primer canal

# Within bout (por época)
metricas_within_epocas = []
for ep in data_band_ch:
    b_ep, _ = detectar_bouts(ep, sfreq, (8.0, 13.0))
    sig_w = extraer_senal_bouts(ep, b_ep)
    if len(sig_w) > D * 10:
        metricas_within_epocas.append(calcular_metricas_ordinales(sig_w))

metrics_within = promediar_metricas(metricas_within_epocas)
print("Metrics within:", metrics_within)

if metrics_within:
    print("✅ Se calcularon métricas within_bout correctamente.")
else:
    print("⚠️ No se pudieron calcular métricas within_bout.")