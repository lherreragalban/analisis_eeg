#!/usr/bin/env python
"""
Módulo 3: Gráficos (Topomaps, Violines, Scatters, Ráfagas) y Estadística Clínica.
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import seaborn as sns
import mne
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*MNE naming conventions.*")
warnings.filterwarnings("ignore", category=FutureWarning, module="seaborn")

FEATURES_DIR = Path("outputs/primary/features")
FIGURES_DIR = Path("outputs/primary/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

METADATA_FILE = Path("kaggle/participants.tsv")
EXAMPLE_EPOCH = Path("outputs/primary/epochs/sub-012_task-Rest_eeg_epochs.fif")

BANDS = ["broadband", "delta", "theta", "alpha", "beta", "gamma"]
CORE_METRICS = ["entropy", "complexity", "fisher_information", "weighted_permutation_entropy"]
BOUT_METRICS = ["n_bouts", "bout_amplitude_mean", "cycles_per_bout", "bouts_per_minute", "oscillatory_occupancy", "bout_duration_mean_s"]

CANALES_A_IGNORAR = ['I1', 'I2', 'Iz', 'Resp'] 
EXCLUDE_SUBJECTS = ["sub-001", "sub-016", "sub-048", "sub-066", "sub-084", "sub-085", "sub-095", "sub-127"]

RESULTADOS_CORRELACIONES = []

def fdr_bh(pvals, alpha=0.05):
    pvals = np.asarray(pvals)
    mask = ~np.isnan(pvals)
    if not mask.any(): return pvals, np.zeros_like(pvals, dtype=bool)
    _, pvals_adj, _, _ = multipletests(pvals[mask], alpha=alpha, method="fdr_bh")
    resultado = np.full_like(pvals, np.nan)
    resultado[mask] = pvals_adj
    rechazados = np.zeros_like(pvals, dtype=bool)
    rechazados[mask] = pvals_adj < alpha
    return resultado, rechazados

def spearman_parcial(x, y, covars):
    mask = ~np.isnan(x) & ~np.isnan(y) & ~np.isnan(covars).any(axis=1)
    x, y, covars = x[mask], y[mask], covars[mask]
    if len(x) < 5: return np.nan, np.nan
    X = sm.add_constant(covars)
    res_x = sm.OLS(x, X).fit().resid
    res_y = sm.OLS(y, X).fit().resid
    return stats.spearmanr(res_x, res_y)

def plot_violines(df, prefix, title_prefix, path_template):
    cols = [f"{prefix}{m}" for m in CORE_METRICS]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"  [Omitido] Columnas no encontradas para {title_prefix}: {missing}")
        return

    for band in BANDS:
        df_band = df[df["band"] == band].copy()
        if df_band.empty: continue
        df_band = df_band.dropna(subset=cols)
        if df_band.empty: continue
        
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        fig.suptitle(f"primary: subject-level {title_prefix} — {band.capitalize()} distributions (D=6)\nEach point is one participant/condition", fontsize=14)
        
        for ax, metric in zip(axes, CORE_METRICS):
            col = f"{prefix}{metric}"
            sns.violinplot(data=df_band, x="group", y=col, hue="group", 
                           palette={"Control": "#56B4E9", "PD": "#F0A040"}, 
                           ax=ax, inner=None, cut=0, legend=False)
            sns.stripplot(data=df_band, x="group", y=col, color="gray", size=2, alpha=0.5, ax=ax)
            
            means = df_band.groupby("group")[col].mean()
            if "Control" in means: ax.hlines(means["Control"], -0.2, 0.2, colors='black', linewidth=2)
            if "PD" in means: ax.hlines(means["PD"], 0.8, 1.2, colors='black', linewidth=2)
            
            pd_vals = df_band[df_band["group"] == "PD"][col].values
            ctrl_vals = df_band[df_band["group"] == "Control"][col].values
            if len(pd_vals) > 1 and len(ctrl_vals) > 1:
                _, p_val = stats.ttest_ind(pd_vals, ctrl_vals, equal_var=False)
                ax.set_title(f"{metric.replace('_', ' ')}\np={p_val:.3f}", fontsize=10)
            else:
                ax.set_title(metric.replace('_', ' '), fontsize=10)
            ax.set_ylabel("Subject-average value")
            ax.set_xlabel("")
            
        fig.tight_layout()
        fig.savefig(path_template.format(band=band), dpi=150)
        plt.close()

def plot_scatters(df, outcome_col, prefix, title_prefix, path_template):
    cols = [f"{prefix}{m}" for m in CORE_METRICS]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"  [Omitido] Columnas no encontradas para {title_prefix}: {missing}")
        return

    df_pd = df[df["group"] == "PD"].copy()
    df_pd = df_pd.dropna(subset=[outcome_col, "age_years", "sex_male"])
    
    for band in BANDS:
        df_band = df_pd[df_pd["band"] == band].copy()
        if df_band.empty: continue
        
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        fig.suptitle(f"primary: PD {title_prefix} vs {outcome_col.upper()}", fontsize=14)
        
        for ax, metric in zip(axes, CORE_METRICS):
            col = f"{prefix}{metric}"
            sub = df_band.dropna(subset=[col])
            if len(sub) < 5:
                ax.set_visible(False)
                continue
                
            rho, pval = spearman_parcial(sub[col].values, sub[outcome_col].values, sub[["age_years", "sex_male"]].values)
            
            RESULTADOS_CORRELACIONES.append({
                "outcome": outcome_col, "analisis": title_prefix, "band": band,
                "metric": metric, "rho": rho, "p_value": pval, "n": len(sub)
            })
            
            sns.regplot(data=sub, x=outcome_col, y=col, ax=ax, 
                        scatter_kws={'alpha':0.6, 's':40}, line_kws={'color':'black'})
            
            ax.set_title(f"{band} / {metric} / D6\nrho={rho:.2f}, p={pval:.3f}", fontsize=10)
            ax.set_ylabel(f"{prefix.replace('_', ' ')}{metric}".strip())
            ax.set_xlabel(outcome_col.upper())
            
        fig.tight_layout()
        fig.savefig(path_template.format(band=band), dpi=150)
        plt.close()

def plot_bouts(df, path_template):
    for band in BANDS:
        df_band = df[df["band"] == band].copy()
        if df_band.empty: continue
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f"primary: subject-level Bout — {band.capitalize()} distributions\nEach point is one participant/condition", fontsize=14)
        
        axes = axes.flatten()
        for ax, metric in zip(axes, BOUT_METRICS):
            if metric not in df_band.columns: continue
            
            sns.violinplot(data=df_band, x="group", y=metric, hue="group",
                           palette={"Control": "#56B4E9", "PD": "#F0A040"}, 
                           ax=ax, inner=None, cut=0, legend=False)
            sns.stripplot(data=df_band, x="group", y=metric, color="gray", size=1.5, alpha=0.4, ax=ax)
            
            means = df_band.groupby("group")[metric].mean()
            if "Control" in means: ax.hlines(means["Control"], -0.2, 0.2, colors='black', linewidth=2)
            if "PD" in means: ax.hlines(means["PD"], 0.8, 1.2, colors='black', linewidth=2)
            
            pd_vals = df_band[df_band["group"] == "PD"][metric].values
            ctrl_vals = df_band[df_band["group"] == "Control"][metric].values
            if len(pd_vals) > 1 and len(ctrl_vals) > 1:
                _, p_val = stats.ttest_ind(pd_vals, ctrl_vals, equal_var=False)
                ax.set_title(f"{metric.replace('_', ' ')}\np={p_val:.3f}", fontsize=10)
            else:
                ax.set_title(metric.replace('_', ' '), fontsize=10)
            ax.set_ylabel("Subject-average value")
            ax.set_xlabel("")
            
        fig.tight_layout()
        fig.savefig(path_template.format(band=band), dpi=150)
        plt.close()

def generar_topomaps(df, epochs_ex):
    print("Generando topomaps...")
    for band in BANDS:
        df_band = df[df["band"] == band].copy()
        for metric in CORE_METRICS:
            group_means = df_band.groupby(["electrode", "group"])[metric].mean().unstack()
            if group_means.empty or "Control" not in group_means or "PD" not in group_means: continue
            
            global_mean = group_means.mean(axis=1)
            global_std = group_means.std(axis=1).replace(0, 1)
            z_scores = (group_means.sub(global_mean, axis=0)).div(global_std, axis=0)
            
            vmax_abs = np.nanmax(np.abs(z_scores.values))
            vmin, vmax = -vmax_abs, vmax_abs
            
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            fig.suptitle(f"primary: {metric.capitalize()} — {band.capitalize()} topomaps (Z-score)")
            
            for ax, group in zip(axes, ["Control", "PD"]):
                vals = z_scores[group]
                data_plot = np.array([vals.get(ch, np.nan) for ch in epochs_ex.ch_names])
                im, _ = mne.viz.plot_topomap(data_plot, epochs_ex.info, axes=ax, cmap="RdBu_r", vlim=(vmin, vmax), show=False, contours=6, sensors=True)
                ax.set_title(group)
                
            cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
            cbar.set_label('Z-score')
            plt.savefig(FIGURES_DIR / f"topomap_{metric}_{band}_zscore.png", dpi=150)
            plt.close()

def main():
    print("Cargando datos...")
    df_subject = pd.read_csv(FEATURES_DIR / "subject_metrics.csv")
    df_electrode = pd.read_csv(FEATURES_DIR / "electrode_metrics.csv")
    
    meta = pd.read_csv(METADATA_FILE, sep="\t")
    meta = meta.rename(columns={"participant_id": "subject_id", "GROUP": "group", "AGE": "age_years", "GENDER": "gender", "MOCA": "moca", "UPDRS": "updrs"})
    meta["sex_male"] = meta["gender"].str.upper().str.startswith("M").astype(float)
    
    df_subject = pd.merge(df_subject, meta[["subject_id", "age_years", "sex_male", "moca", "updrs"]], on="subject_id", how="left")
    df_subject = df_subject[~df_subject["subject_id"].isin(EXCLUDE_SUBJECTS)]
    df_electrode = df_electrode[~df_electrode["subject_id"].isin(EXCLUDE_SUBJECTS)]
    
    epochs_ex = mne.read_epochs(EXAMPLE_EPOCH, preload=True, verbose=False)
    epochs_ex.pick([ch for ch in epochs_ex.ch_names if ch not in CANALES_A_IGNORAR])
    
    print("Generando gráficos...")
    # Global (Broadband)
    plot_violines(df_subject, prefix="", title_prefix="Global", path_template=str(FIGURES_DIR / "dist_global_{band}.png"))
    plot_scatters(df_subject, "moca", prefix="", title_prefix="Global", path_template=str(FIGURES_DIR / "corr_moca_global_{band}.png"))
    plot_scatters(df_subject, "updrs", prefix="", title_prefix="Global", path_template=str(FIGURES_DIR / "corr_updrs_global_{band}.png"))
    
    # Within Bout
    plot_violines(df_subject, prefix="within_bout_", title_prefix="Within Bout", path_template=str(FIGURES_DIR / "dist_within_bout_{band}.png"))
    plot_scatters(df_subject, "moca", prefix="within_bout_", title_prefix="Within Bout", path_template=str(FIGURES_DIR / "corr_moca_within_bout_{band}.png"))
    plot_scatters(df_subject, "updrs", prefix="within_bout_", title_prefix="Within Bout", path_template=str(FIGURES_DIR / "corr_updrs_within_bout_{band}.png"))
    
    # Inter Bout
    plot_violines(df_subject, prefix="inter_bout_", title_prefix="Inter Bout", path_template=str(FIGURES_DIR / "dist_inter_bout_{band}.png"))
    plot_scatters(df_subject, "moca", prefix="inter_bout_", title_prefix="Inter Bout", path_template=str(FIGURES_DIR / "corr_moca_inter_bout_{band}.png"))
    plot_scatters(df_subject, "updrs", prefix="inter_bout_", title_prefix="Inter Bout", path_template=str(FIGURES_DIR / "corr_updrs_inter_bout_{band}.png"))
    
    # Bouts
    plot_bouts(df_subject, path_template=str(FIGURES_DIR / "dist_bouts_{band}.png"))

    # Topomaps
    generar_topomaps(df_electrode, epochs_ex)

    # Guardar CSV de correlaciones con FDR
    df_corr = pd.DataFrame(RESULTADOS_CORRELACIONES)
    if not df_corr.empty:
        df_corr["q_value"] = np.nan
        for (outcome, analisis), group in df_corr.groupby(["outcome", "analisis"]):
            _, q_vals, _, _ = multipletests(group["p_value"], alpha=0.05, method="fdr_bh")
            df_corr.loc[group.index, "q_value"] = q_vals
        df_corr["significant_fdr"] = df_corr["q_value"] < 0.05
        df_corr["significant_raw"] = df_corr["p_value"] < 0.05
        df_corr = df_corr.sort_values(["outcome", "analisis", "p_value"])
        df_corr.to_csv(FIGURES_DIR / "correlaciones_clinicas.csv", index=False)
        print(f"✅ Correlaciones guardadas en {FIGURES_DIR / 'correlaciones_clinicas.csv'}")

    print(f"✅ Gráficos generados en {FIGURES_DIR}")

if __name__ == "__main__":
    main()