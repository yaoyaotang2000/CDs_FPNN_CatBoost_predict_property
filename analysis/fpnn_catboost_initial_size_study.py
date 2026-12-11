
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Learning curve for 0.5 FPNN + 0.5 CatBoost using initial + history data.

Purpose
-------
1. Merge the initial dataset with measured rows in observed_history.xlsx.
2. Standardize recipe columns and calculate missing precursor mmol values.
3. Preserve explicit success labels and optionally infer missing labels from QY.
4. Remove success=0 rows before Ex/Em/QY regression.
5. Compare FPNN, CatBoost, and the fixed 0.5/0.5 ensemble at increasing
   training sizes using paired fixed-test learning curves.

Important evaluation design
---------------------------
- Within each repeat, the held-out test set is fixed for every training size.
- Training subsets are nested: N=20 is contained in N=40, etc.
- NN/CatBoost early stopping uses an inner validation subset drawn only from
  the current training subset. The held-out test set is never used for tuning.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset


MOLECULAR_WEIGHTS = {
    "Salicylic acid": 138.12, "DL-Methionine": 149.21, "Glucose": 180.16,
    "2-Aminoterephthalic acid": 181.14, "L-Leucine": 131.17,
    "Dopamine hydrochloride": 189.64, "Urea": 60.06,
    "L-Phenylalanine": 165.19, "Polyaniline": 91.13,
    "p-Aminobenzenesulfonic acid": 173.19,
    "p-Phenylenediamine": 108.14, "L-Cystine": 240.30,
    "L-Cysteine": 121.16, "m-Phenylenediamine": 108.14,
    "o-Phenylenediamine": 108.14, "Neutral Red": 288.78,
    "Citric acid": 192.12, "Glycine": 75.07, "L-Lysine": 146.19,
    "L-Tyrosine": 181.19, "Melamine": 126.12,
    "p-Aminophenol": 109.13, "L-Serine": 105.09,
    "L-Threonine": 119.12, "Ethanolamine": 61.08,
    "Terephthalic acid": 166.13, "Thiourea": 76.12,
    "Tartaric acid": 150.09,
}


@dataclass
class StudyCfg:
    initial_training_file: str = "./data/output_with_molar_amount_pubchem.xlsx"
    observed_history_file: str = "./data/observed_history.xlsx"
    smiles_path: str = "./data/compound_smiles.xlsx"
    updated_02_path: str = "./02_train_fp_catboost_cycle.py"
    ensemble_cv_path: str = "./fp_process_catboost_ensemble_cv_success_only.py"
    output_dir: str = "./fpnn_catboost_initial_size_study"

    training_sizes: tuple = (20, 40, 60, 80, 120, 160, 200)
    n_repeats: int = 5
    test_fraction: float = 0.20
    inner_val_fraction: float = 0.15
    seed: int = 42

    success_threshold: float = 0.5
    success_qy_threshold: float = 3.0
    fill_missing_success_from_qy: bool = True
    reagent_1_mL_default: float = 15.0
    drop_duplicate_recipes: bool = True
    require_measured_history_targets: bool = True

    nn_weight: float = 0.5
    catboost_weight: float = 0.5
    dpi: int = 400


def read_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p.resolve()}")
    return pd.read_excel(p) if p.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(p)


def standardize(df: pd.DataFrame, cfg: StudyCfg) -> pd.DataFrame:
    out = df.copy()
    rename = {
        "reagent": "reagent_1", "mass_1": "mass_1_g", "mass_2": "mass_2_g",
        "Mass1(g)": "mass_1_g", "Mass2(g)": "mass_2_g",
        "stokes_shift": "stoke_shift",
    }
    for old, new in rename.items():
        if old in out.columns and new not in out.columns:
            out = out.rename(columns={old: new})

    if "reagent_1_mL" not in out.columns:
        out["reagent_1_mL"] = cfg.reagent_1_mL_default
    for col in ("pre_1_mmol", "pre_2_mmol"):
        if col not in out.columns:
            out[col] = np.nan

    for i, row in out.iterrows():
        for k in (1, 2):
            mmol_col, mass_col, precursor_col = (
                f"pre_{k}_mmol", f"mass_{k}_g", f"precursor_{k}"
            )
            if pd.isna(row.get(mmol_col, np.nan)):
                precursor = str(row.get(precursor_col, ""))
                mass = row.get(mass_col, np.nan)
                if precursor in MOLECULAR_WEIGHTS and pd.notna(mass):
                    out.loc[i, mmol_col] = (
                        float(mass) / MOLECULAR_WEIGHTS[precursor] * 1000.0
                    )

    if "Stokes_shift_nm" not in out.columns and {
        "Em_max_nm", "Ex_max_nm"
    }.issubset(out.columns):
        out["Stokes_shift_nm"] = (
            pd.to_numeric(out["Em_max_nm"], errors="coerce")
            - pd.to_numeric(out["Ex_max_nm"], errors="coerce")
        )
    if "stoke_shift" not in out.columns and "Stokes_shift_nm" in out.columns:
        out["stoke_shift"] = out["Stokes_shift_nm"]

    if "success" not in out.columns:
        out["success"] = np.nan
    out["success"] = pd.to_numeric(out["success"], errors="coerce")
    if cfg.fill_missing_success_from_qy and "QY_%" in out.columns:
        qy = pd.to_numeric(out["QY_%"], errors="coerce")
        missing = out["success"].isna() & qy.notna()
        out.loc[missing, "success"] = (
            qy.loc[missing] >= cfg.success_qy_threshold
        ).astype(int)
    return out


def recipe_key(df: pd.DataFrame) -> pd.Series:
    keys = []
    for _, r in df.iterrows():
        a1 = r.get("mass_1_g", r.get("pre_1_mmol", np.nan))
        a2 = r.get("mass_2_g", r.get("pre_2_mmol", np.nan))
        keys.append((
            str(r.get("precursor_1", "")), str(r.get("precursor_2", "")),
            str(r.get("reagent_1", "")),
            int(r["temperature"]) if pd.notna(r.get("temperature")) else -999,
            int(r["time_h"]) if pd.notna(r.get("time_h")) else -999,
            round(float(a1), 6) if pd.notna(a1) else None,
            round(float(a2), 6) if pd.notna(a2) else None,
        ))
    return pd.Series(keys, index=df.index)


def merge_initial_and_history(cfg: StudyCfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    initial = standardize(read_table(cfg.initial_training_file), cfg)
    initial["data_source"] = "initial_training"

    history = standardize(read_table(cfg.observed_history_file), cfg)
    if cfg.require_measured_history_targets:
        history = history.dropna(
            subset=["Ex_max_nm", "Em_max_nm", "QY_%"]
        ).copy()
    history["data_source"] = "observed_history"

    merged = pd.concat([initial, history], ignore_index=True, sort=False)
    required = [
        "precursor_1", "precursor_2", "reagent_1", "temperature", "time_h",
        "pre_1_mmol", "pre_2_mmol", "Ex_max_nm", "Em_max_nm", "QY_%",
        "success",
    ]
    missing = [c for c in required if c not in merged.columns]
    if missing:
        raise ValueError(f"Merged data missing required columns: {missing}")

    before_required = len(merged)
    merged = merged.dropna(subset=required).copy()
    merged["recipe_key"] = recipe_key(merged)
    before_dedup = len(merged)
    if cfg.drop_duplicate_recipes:
        # History is appended after initial data; keep='last' retains the latest result.
        merged = merged.drop_duplicates("recipe_key", keep="last").reset_index(drop=True)
    after_dedup = len(merged)

    success = pd.to_numeric(merged["success"], errors="coerce")
    success_only = merged.loc[success >= cfg.success_threshold].reset_index(drop=True)
    if len(success_only) < min(cfg.training_sizes):
        raise ValueError(
            f"Only {len(success_only)} successful rows remain, fewer than the "
            f"minimum requested training size {min(cfg.training_sizes)}."
        )

    audit = pd.DataFrame([{
        "n_initial_rows": len(initial), "n_measured_history_rows": len(history),
        "n_merged_before_required_drop": before_required,
        "n_after_required_drop": before_dedup,
        "n_after_dedup": after_dedup,
        "n_success_1_for_property_models": len(success_only),
        "n_success_0_excluded": int((success < cfg.success_threshold).sum()),
        "n_initial_retained_success": int(
            (success_only.data_source == "initial_training").sum()
        ),
        "n_history_retained_success": int(
            (success_only.data_source == "observed_history").sum()
        ),
    }])
    return success_only, audit


def import_module_from_path(name: str, path: str):
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Required Python source not found: {p}")
    spec = importlib.util.spec_from_file_location(name, p)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build_aligned_model_data(cfg: StudyCfg, merged_success: pd.DataFrame, base):
    """Reuse the success-only loader by saving one auditable merged input."""
    out = Path(cfg.output_dir)
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    merged_path = data_dir / "merged_success_only_input.csv"
    merged_success.to_csv(merged_path, index=False, encoding="utf-8-sig")

    data_cfg = base.DataCfg(
        data_path=str(merged_path), smiles_path=cfg.smiles_path,
        training_script_path=cfg.updated_02_path,
        success_positive_threshold=cfg.success_threshold,
        success_only=True, minimum_success_rows=min(cfg.training_sizes),
    )
    df, dataset, cat_data, loader_audit = base.load_success_only_aligned_data(data_cfg)
    return df, dataset, cat_data, loader_audit


def summarize(records: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        c for c in records.columns
        if c.endswith("_MAE") or c.endswith("_RMSE") or c.endswith("_R2")
        or c == "R2_mean"
    ]
    rows = []
    for (n, model, split), g in records.groupby(["train_size", "model", "split"]):
        row = {"train_size":n, "model":model, "split":split, "n_repeats":len(g)}
        for c in metric_cols:
            row[f"{c}_mean"] = g[c].mean()
            row[f"{c}_sd"] = g[c].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def run_learning_curve(cfg: StudyCfg, dataset, cat_data, base):
    base.set_seed(cfg.seed)
    device = base.get_device()
    n_total = len(dataset)
    records = []

    train_cfg = base.TrainCfg()
    cb_cfg = base.CatBoostCfg()
    all_idx = np.arange(n_total)

    for repeat in range(1, cfg.n_repeats + 1):
        pool_idx, test_idx = train_test_split(
            all_idx, test_size=cfg.test_fraction,
            random_state=cfg.seed + 1000 * repeat, shuffle=True,
        )
        rng = np.random.default_rng(cfg.seed + repeat)
        nested_order = rng.permutation(pool_idx)
        sizes = sorted(set(
            [n for n in cfg.training_sizes if n <= len(pool_idx)] + [len(pool_idx)]
        ))

        for n in sizes:
            train_idx = nested_order[:n].tolist()
            fit_idx, val_idx = train_test_split(
                train_idx, test_size=cfg.inner_val_fraction,
                random_state=cfg.seed + 1000 * repeat + n, shuffle=True,
            )
            fit_idx, val_idx = list(fit_idx), list(val_idx)
            test_list = list(test_idx)
            base.set_seed(cfg.seed + 1000 * repeat + n)

            fit_loader = DataLoader(
                Subset(dataset, fit_idx), batch_size=train_cfg.batch_size,
                shuffle=True, collate_fn=base.custom_collate_fn,
            )
            val_loader = DataLoader(
                Subset(dataset, val_idx), batch_size=train_cfg.batch_size,
                shuffle=False, collate_fn=base.custom_collate_fn,
            )
            train_loader = DataLoader(
                Subset(dataset, train_idx), batch_size=train_cfg.batch_size,
                shuffle=False, collate_fn=base.custom_collate_fn,
            )
            test_loader = DataLoader(
                Subset(dataset, test_list), batch_size=train_cfg.batch_size,
                shuffle=False, collate_fn=base.custom_collate_fn,
            )

            y_fit = base.get_y_raw(dataset, fit_idx)
            y_train = base.get_y_raw(dataset, train_idx)
            y_test = base.get_y_raw(dataset, test_list)
            scaler = StandardScaler().fit(y_fit)

            nn_model = base.FPProcessNN()
            nn_model = base.train_fp_process_nn(
                nn_model, fit_loader, val_loader, scaler, device, train_cfg
            )
            nn_train = base.predict_nn(nn_model, train_loader, scaler, device)
            nn_test = base.predict_nn(nn_model, test_loader, scaler, device)

            cb_train, cb_test = base.train_catboost_for_fold(
                cat_data=cat_data, fit_idx=fit_idx, val_idx=val_idx,
                tr_idx=train_idx, te_idx=test_list,
                run_id=repeat * 100 + n, seed=cfg.seed, cfg=cb_cfg,
            )
            ens_train = cfg.nn_weight * nn_train + cfg.catboost_weight * cb_train
            ens_test = cfg.nn_weight * nn_test + cfg.catboost_weight * cb_test
            pred_sets = {
                "FPNN": (nn_train, nn_test),
                "CatBoost": (cb_train, cb_test),
                "0.5FPNN+0.5CatBoost": (ens_train, ens_test),
            }
            for model, (pred_tr, pred_te) in pred_sets.items():
                for split, truth, pred in (
                    ("train", y_train, pred_tr), ("test", y_test, pred_te)
                ):
                    metrics = base.calc_metrics_multi(truth, pred)
                    records.append({
                        "repeat":repeat, "train_size":n, "model":model,
                        "split":split, "n_test":len(test_list), **metrics,
                    })
            print(
                f"[repeat {repeat}/{cfg.n_repeats}] N={n}, "
                f"ensemble test R2={base.calc_metrics_multi(y_test, ens_test)['R2_mean']:.3f}"
            )
    return pd.DataFrame(records)


def make_figures(summary: pd.DataFrame, cfg: StudyCfg):
    out = Path(cfg.output_dir) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")
    colors = {"FPNN":"#3B75AF", "CatBoost":"#E18727",
              "0.5FPNN+0.5CatBoost":"#2D8F72"}
    test = summary[summary.split.eq("test")]
    train = summary[summary.split.eq("train")]
    ens = test[test.model.eq("0.5FPNN+0.5CatBoost")].sort_values("train_size")

    fig, axes = plt.subplots(2,2,figsize=(11.4,8.4),constrained_layout=True)
    ax=axes[0,0]
    for model in colors:
        g=test[test.model.eq(model)].sort_values("train_size")
        ax.errorbar(g.train_size,g.R2_mean_mean,yerr=g.R2_mean_sd,
                    fmt="-o",capsize=3,lw=1.8,color=colors[model],label=model)
    ax.axhline(0,color="black",lw=.7); ax.legend(fontsize=8)
    ax.set(xlabel="Number of successful training samples",ylabel=r"Mean test $R^2$")
    ax.set_title("a  Model performance versus data size",loc="left",fontweight="bold")

    ax=axes[0,1]
    specs=[("Ex_max_nm_R2","Ex", "#3167A5"),("Em_max_nm_R2","Em","#D97921"),
           ("QY_%_R2","QY","#2C8B6F")]
    for key,label,color in specs:
        ax.errorbar(ens.train_size,ens[f"{key}_mean"],yerr=ens[f"{key}_sd"],
                    fmt="-o",capsize=3,lw=1.8,color=color,label=label)
    ax.axhline(0,color="black",lw=.7); ax.legend()
    ax.set(xlabel="Number of successful training samples",ylabel=r"Test $R^2$")
    ax.set_title("b  Target-specific ensemble learning curves",loc="left",fontweight="bold")

    ax=axes[1,0]
    # Normalize each MAE to its smallest-N value to compare targets with different units.
    for key,label,color in [("Ex_max_nm_MAE","Ex", "#3167A5"),
                            ("Em_max_nm_MAE","Em","#D97921"),
                            ("QY_%_MAE","QY","#2C8B6F")]:
        y=ens[f"{key}_mean"].to_numpy(); sd=ens[f"{key}_sd"].to_numpy()
        base_value=y[0]
        ax.errorbar(ens.train_size,y/base_value,yerr=sd/base_value,
                    fmt="-o",capsize=3,lw=1.8,color=color,label=label)
    ax.axhline(1,color="#667085",ls="--",lw=1); ax.legend()
    ax.set(xlabel="Number of successful training samples",
           ylabel="Relative test MAE (smallest N = 1)")
    ax.set_title("c  Error reduction with data accumulation",loc="left",fontweight="bold")

    ax=axes[1,1]
    tr=train[train.model.eq("0.5FPNN+0.5CatBoost")][
        ["train_size","R2_mean_mean","R2_mean_sd"]
    ].sort_values("train_size")
    ax.errorbar(tr.train_size,tr.R2_mean_mean,yerr=tr.R2_mean_sd,
                fmt="-o",capsize=3,color="#C76B2A",label="Training")
    ax.errorbar(ens.train_size,ens.R2_mean_mean,yerr=ens.R2_mean_sd,
                fmt="-o",capsize=3,color="#2D6DA3",label="Fixed held-out")
    ax.legend(); ax.axhline(0,color="black",lw=.7)
    ax.set(xlabel="Number of successful training samples",ylabel=r"Mean $R^2$")
    ax.set_title("d  Generalization gap",loc="left",fontweight="bold")

    fig.suptitle("Data-size dependence of the 0.5FPNN + 0.5CatBoost model",
                 fontsize=14,fontweight="bold")
    for ext in ("png","pdf","svg"):
        fig.savefig(out/f"Fig_initial_size_model_performance.{ext}",
                    dpi=cfg.dpi if ext=="png" else None,bbox_inches="tight")
    plt.close(fig)


def main():
    cfg=StudyCfg()
    out=Path(cfg.output_dir); (out/"data").mkdir(parents=True,exist_ok=True)
    with open(out/"study_config.json","w",encoding="utf-8") as f:
        json.dump(asdict(cfg),f,ensure_ascii=False,indent=2)

    merged,audit=merge_initial_and_history(cfg)
    audit.to_csv(out/"data"/"dataset_merge_audit.csv",index=False,encoding="utf-8-sig")
    base=import_module_from_path("success_ensemble_base",cfg.ensemble_cv_path)
    aligned,dataset,cat_data,loader_audit=build_aligned_model_data(cfg,merged,base)
    loader_audit.to_csv(out/"data"/"model_loader_audit.csv",index=False,encoding="utf-8-sig")

    records=run_learning_curve(cfg,dataset,cat_data,base)
    summary=summarize(records)
    records.to_csv(out/"data"/"initial_size_all_repeats.csv",index=False,encoding="utf-8-sig")
    summary.to_csv(out/"data"/"initial_size_summary_mean_sd.csv",index=False,encoding="utf-8-sig")
    make_figures(summary,cfg)
    print(f"Results saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
