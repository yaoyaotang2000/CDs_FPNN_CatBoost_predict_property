# -*- coding: utf-8 -*-
"""Reviewer ablation: joint three-output FPProcessNN vs three independent FPProcessNNs.

Place this script in the original project root (next to model/ and data/).
Open in PyCharm and click Run. No command-line arguments are needed.
Edit Cfg below to change experiment settings.

No saved model weights, external feature-selection files or BO results are used.
All models are retrained inside identical outer folds, using only the original
training dataset (not the expanded cycle-18 data or observed_history.xlsx).
"""
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ========================== PyCharm 参数配置 ==========================

PROJECT_DIR = Path(__file__).resolve().parent


@dataclass
class Cfg:
    # 仅使用原始训练数据，不加载闭环新增实验数据。
    data: str = str(PROJECT_DIR / "data" / "output_with_molar_amount_pubchem.xlsx")
    smiles: str = str(PROJECT_DIR / "data" / "compound_smiles.xlsx")
    out: str = str(PROJECT_DIR / "model_single_multi_output")

    # 与原始属性模型设置保持一致：仅使用 success=1 且三项目标均有效的样本。
    # 若原始数据缺少 success 标记，按照原训练脚本的 QY >= 3% 规则填充。
    # 已有 success=0/1 标签始终优先，不会被 QY 阈值覆盖。
    success_column: str = "success"
    all_complete: bool = False
    allow_qy_fallback: bool = True
    use_data_process: bool = False  # 原表缺少必要字段时，可按项目原有预处理方式改为 True

    # 分组 CV，防止相同模型输入跨训练集/测试集。
    # input_group: 相同前体组合、溶剂、温度、时间及前体摩尔比例分到同一折
    # pair_group: 相同前体组合分到同一折（更严格）
    # random: 普通随机 KFold（仅用于与既往随机 CV 比较）
    split: str = "input_group"
    folds: int = 5
    split_seeds: tuple = (42, 2024, 3407)
    model_seeds: tuple = (42, 2024, 3407, 777, 1024)

    # 与现有 FPProcessNN 模型保持相同超参数。
    epochs: int = 300
    lr: float = 2e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    grad_clip: float = 1.0
    device: str = "auto"  # auto / cpu / cuda
    threads: int = 1

    # True: 仅验证程序能否运行（5 epochs、1次3折CV、1个训练种子）。
    # False: 正式论文消融（3次5折CV、5个训练种子）。
    quick_test: bool = False


# ===================================================================
TARGETS = ["Ex_max_nm", "Em_max_nm", "QY_%"]
METRIC_TARGETS = TARGETS + ["Stokes_shift_nm"]
TARGET_LABELS = ["Excitation", "Emission", "QY", "Stokes shift"]
MULTI, SINGLE = "Multi-output", "Single-output"
SOLVENT = {
    "water": {"dielectric_constant": 80.1, "pi_star": 1.09, "HBD": 1.17,
              "HBA": 0.47, "ET30": 63.1, "pKa": 15.7, "ORP_mV": 300,
              "density_g_cm3": 0.997, "specific_heat_J_gK": 4.18,
              "viscosity_mPa_s": 0.89, "boiling_point_C": 100},
    "dimethylformamide": {"dielectric_constant": 36.7, "pi_star": 0.88,
                         "HBD": 0.00, "HBA": 0.69, "ET30": 43.2, "pKa": 29,
                         "ORP_mV": 200, "density_g_cm3": 0.944,
                         "specific_heat_J_gK": 2.47, "viscosity_mPa_s": 0.92,
                         "boiling_point_C": 153},
    "ethanol": {"dielectric_constant": 24.6, "pi_star": 0.54, "HBD": 0.86,
                "HBA": 0.75, "ET30": 51.9, "pKa": 16, "ORP_mV": 50,
                "density_g_cm3": 0.789, "specific_heat_J_gK": 2.44,
                "viscosity_mPa_s": 1.2, "boiling_point_C": 78.37},
    "sulfuric acid": {"dielectric_constant": 83, "pi_star": 1.11, "HBD": 1.22,
                      "HBA": 0.48, "ET30": 64.8, "pKa": 0.0, "ORP_mV": 800,
                      "density_g_cm3": 1.05, "specific_heat_J_gK": 3.8,
                      "viscosity_mPa_s": 1.2, "boiling_point_C": 100},
    "phosphoric acid": {"dielectric_constant": 82, "pi_star": 1.10,
                        "HBD": 1.21, "HBA": 0.47, "ET30": 64.0, "pKa": 1.0,
                        "ORP_mV": 700, "density_g_cm3": 1.05,
                        "specific_heat_J_gK": 3.6, "viscosity_mPa_s": 1.1,
                        "boiling_point_C": 100},
}


def read_table(path):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing input: {p.resolve()}")
    return pd.read_excel(p) if p.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(p)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def name(x):
    return str(x).strip().casefold()


def prepare_data(cfg, out):
    from model.model import CarbonDotFeaturizer

    raw = read_table(cfg.data).copy()
    raw["_source_row"] = np.arange(len(raw), dtype=int)
    audit = {"n_input": len(raw), "success_column": cfg.success_column}
    required = TARGETS + ["precursor_1", "precursor_2", "reagent_1",
                          "temperature", "time_h", "pre_1_mmol", "pre_2_mmol"]
    missing = [c for c in required if c not in raw]
    if missing and not cfg.use_data_process:
        raise ValueError(f"Missing columns: {missing}. If the training pipeline creates them, set Cfg.use_data_process = True.")
    if cfg.use_data_process:
        from model.model import data_process
        raw = data_process(raw.copy())
        if not isinstance(raw, pd.DataFrame):
            raise TypeError("data_process must return a DataFrame")
        if "_source_row" not in raw:
            raise ValueError("data_process removed _source_row; retain it in the project preprocessing to audit row identity.")
    missing = [c for c in required if c not in raw]
    if missing:
        raise ValueError(f"Missing required columns after preprocessing: {missing}")
    numeric = TARGETS + ["temperature", "time_h", "pre_1_mmol", "pre_2_mmol"]
    for c in numeric:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    complete = np.isfinite(raw[numeric].to_numpy(dtype=float)).all(axis=1)
    complete &= raw[["precursor_1", "precursor_2", "reagent_1"]].notna().all(axis=1)
    audit["n_incomplete"] = int((~complete).sum())
    df = raw.loc[complete].copy()
    audit["n_complete"] = len(df)
    if not cfg.all_complete:
        col = cfg.success_column
        if col not in df:
            matches = [c for c in df.columns if isinstance(c, str) and c.casefold() == col.casefold()]
            if len(matches) == 1:
                col = matches[0]
        if col in df:
            lab = df[col].astype(str).str.strip().str.lower().replace(
                {"true": "1", "false": "0", "yes": "1", "no": "0"})
            lab = pd.to_numeric(lab, errors="coerce")
            invalid = df[col].notna() & ~lab.isin([0, 1])
            if invalid.any():
                raise ValueError(f"Unrecognized nonempty success labels: {df.loc[invalid, col].unique().tolist()}")
        else:
            lab = pd.Series(np.nan, index=df.index)
        audit["n_missing_success_complete"] = int(lab.isna().sum())
        if lab.isna().any():
            if not cfg.allow_qy_fallback:
                raise ValueError("Missing success labels. Set Cfg.success_column appropriately, "
                                 "or set Cfg.allow_qy_fallback = True if training inferred success from QY >= 3%.")
            print(f"[DATA] Inferring {int(lab.isna().sum())} missing success labels from QY >= 3%.", flush=True)
            lab = lab.fillna((df["QY_%"] >= 3.0).astype(int))
        df = df.loc[lab == 1].copy()
    audit["n_used"] = len(df)
    if len(df) < cfg.folds * 2:
        raise ValueError(f"Too few eligible rows: {len(df)}")
    if ((df["pre_1_mmol"] < 0) | (df["pre_2_mmol"] < 0)).any():
        raise ValueError("Negative precursor quantities detected.")
    if ((df["QY_%"] < 0) | (df["QY_%"] > 100)).any():
        raise ValueError("QY_% outside 0–100. Verify the unit and source data.")

    df = df.reset_index(drop=True)
    df["sample_id"] = np.arange(len(df), dtype=int)
    df["Stokes_shift_nm"] = df["Em_max_nm"] - df["Ex_max_nm"]
    fp = CarbonDotFeaturizer(read_table(cfg.smiles), SOLVENT)
    f1, f2, gp, pair_groups, input_groups = [], [], [], [], []
    for _, row in df.iterrows():
        a, b = str(row["precursor_1"]).strip(), str(row["precursor_2"]).strip()
        reagent = name(row["reagent_1"])
        if reagent == "dmf":
            reagent = "dimethylformamide"
        if reagent not in SOLVENT:
            raise ValueError(f"Unsupported solvent: {reagent}")
        m1, m2 = float(row["pre_1_mmol"]), float(row["pre_2_mmol"])
        ratio = m1 / (m1 + m2) if m1 + m2 > 0 else 0.5
        f1.append(np.asarray(fp.fingerprints(a), dtype=np.float32).reshape(-1))
        f2.append(np.asarray(fp.fingerprints(b), dtype=np.float32).reshape(-1))
        s = torch.as_tensor(fp.solvent_feat(reagent), dtype=torch.float32).reshape(-1)
        r = torch.as_tensor(fp.reaction_feat(row["temperature"], row["time_h"]), dtype=torch.float32).reshape(-1)
        gp.append(torch.cat([s, r, torch.tensor([ratio], dtype=torch.float32)]).numpy())
        # A reversed precursor order or the same model-visible recipe must not cross folds.
        aa, bb = name(a), name(b)
        rr = ratio if aa <= bb else 1.0 - ratio
        pair = json.dumps(sorted([aa, bb]), ensure_ascii=False)
        pair_groups.append(pair)
        input_groups.append(json.dumps([pair, reagent, round(float(row["temperature"]), 4),
                                        round(float(row["time_h"]), 4), round(rr, 4)], ensure_ascii=False))
    arrays = tuple(np.stack(x).astype(np.float32) for x in [f1, f2, gp])
    expected = [679, 679, 14]
    for x, d in zip(arrays, expected):
        if x.shape[1] != d or not np.isfinite(x).all():
            raise ValueError(f"Expected finite feature shape (N,{d}); got {x.shape}. Check original featurizer.")
    df["precursor_pair_group"] = pair_groups
    df["model_input_group"] = input_groups
    audit.update({"n_pair_groups": len(set(pair_groups)),
                  "n_input_groups": len(set(input_groups)), "nn_input_dimensions": expected})
    df.to_csv(out / "evaluated_samples.csv", index=False)
    df[TARGETS].corr("pearson").to_csv(out / "target_pearson_correlation.csv")
    df[TARGETS].corr("spearman").to_csv(out / "target_spearman_correlation.csv")
    (out / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return df, arrays, df[TARGETS].to_numpy(dtype=np.float32)


class FingerprintEncoderSmall(nn.Module):
    def __init__(self, input_dim=679, latent_dim=32, dropout=0.30):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(128, latent_dim), nn.ReLU())

    def forward(self, x):
        return self.net(x.float())


class ProcessEncoderSmall(nn.Module):
    def __init__(self, input_dim=14, out_dim=16, dropout=0.10):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, out_dim), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x.float())


class FPProcessNN(nn.Module):
    """Same architecture as the uploaded script; only output_dim changes."""
    def __init__(self, output_dim=3):
        super().__init__()
        self.fp_encoder = FingerprintEncoderSmall()
        self.proc_encoder = ProcessEncoderSmall()
        self.fusion_mlp = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Dropout(0.30),
                                        nn.Linear(64, 64), nn.GELU())
        self.head = nn.Sequential(nn.Linear(80, 64), nn.GELU(), nn.Dropout(0.30),
                                  nn.Linear(64, output_dim))

    def forward(self, fps_1, fps_2, global_feat):
        f1, f2 = self.fp_encoder(fps_1), self.fp_encoder(fps_2)
        fusion = self.fusion_mlp(torch.cat([f1 + f2, torch.abs(f1 - f2)], dim=-1))
        proc = self.proc_encoder(global_feat)
        return self.head(torch.cat([fusion, proc], dim=-1))


def split_indices(df, cfg, seed):
    if cfg.split == "random":
        yield from KFold(n_splits=cfg.folds, shuffle=True, random_state=seed).split(df)
        return
    col = "model_input_group" if cfg.split == "input_group" else "precursor_pair_group"
    groups = df[col].to_numpy()
    unique, counts = np.unique(groups, return_counts=True)
    if len(unique) < cfg.folds:
        raise ValueError(f"Only {len(unique)} groups for {cfg.folds} folds")
    rng = np.random.default_rng(seed)
    # Balanced group folds: decreasing group size, random ordering of ties.
    order = rng.permutation(len(unique))
    order = order[np.argsort(-counts[order], kind="stable")]
    buckets = [[] for _ in range(cfg.folds)]
    loads = np.zeros(cfg.folds, dtype=int)
    for j in order:
        choices = np.flatnonzero(loads == loads.min())
        fold = int(rng.choice(choices))
        buckets[fold].append(unique[j])
        loads[fold] += counts[j]
    for bucket in buckets:
        test_mask = np.isin(groups, bucket)
        yield np.flatnonzero(~test_mask), np.flatnonzero(test_mask)


def train_predict(train_x, train_y, test_x, output_dim, seed, cfg, device):
    seed_everything(seed)
    model = FPProcessNN(output_dim).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    x = tuple(torch.as_tensor(a, dtype=torch.float32, device=device) for a in train_x)
    xt = tuple(torch.as_tensor(a, dtype=torch.float32, device=device) for a in test_x)
    y = torch.as_tensor(train_y, dtype=torch.float32, device=device)
    perm_rng = np.random.default_rng(seed)
    start = time.perf_counter()
    model.train()
    for _ in range(cfg.epochs):
        # Matched minibatch ordering for joint and independently trained models.
        order = perm_rng.permutation(len(y))
        for k in range(0, len(y), cfg.batch_size):
            ids = torch.as_tensor(order[k:k + cfg.batch_size], device=device)
            optim.zero_grad(set_to_none=True)
            pred = model(*(a[ids] for a in x))
            loss = nn.functional.mse_loss(pred, y[ids])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss; check inputs and training configuration.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optim.step()
    model.eval()
    with torch.no_grad():
        pred = model(*xt).cpu().numpy()
    return pred, time.perf_counter() - start


def extend_targets(values):
    return np.column_stack([values, values[:, 1] - values[:, 0]])


def metrics(y, pred):
    return {"MAE": float(mean_absolute_error(y, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "R2": float(r2_score(y, pred)) if len(y) >= 2 and np.var(y) > 0 else np.nan}


def oof_records(df, ids, y, m, s, scaler, repeat, fold, seed_label):
    yt, pm, ps = map(extend_targets, [y[ids], m, s])
    records = []
    for j, target in enumerate(METRIC_TARGETS):
        for k, idx in enumerate(ids):
            records.append({"repeat": repeat, "fold": fold, "model_seed": seed_label,
                            "sample_id": int(idx), "source_row": df.loc[idx, "_source_row"],
                            "target": target, "measured": yt[k, j],
                            "multi_pred": pm[k, j], "single_pred": ps[k, j],
                            "train_target_sd": scaler.scale_[j] if j < 3 else np.nan})
    return records


def summarize_predictions(oof, grouping):
    rows = []
    for key, chunk in oof.groupby(grouping, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        common = dict(zip(grouping, key))
        for model, col in [(MULTI, "multi_pred"), (SINGLE, "single_pred")]:
            rows.append({**common, "model": model, "n": len(chunk),
                         **metrics(chunk["measured"], chunk[col])})
    return pd.DataFrame(rows)


def paired_deltas(metric_df, keys):
    multi = metric_df.loc[metric_df.model == MULTI].set_index(keys)
    single = metric_df.loc[metric_df.model == SINGLE].set_index(keys)
    out = multi[["MAE", "RMSE", "R2"]].join(
        single[["MAE", "RMSE", "R2"]], lsuffix="_multi", rsuffix="_single").reset_index()
    for m in ["MAE", "RMSE", "R2"]:
        out[f"delta_{m}_multi_minus_single"] = out[f"{m}_multi"] - out[f"{m}_single"]
    return out


def summarize_and_plot(oof, seed_oof, out):
    oof.to_csv(out / "ensemble_oof_predictions.csv", index=False)
    seed_oof.to_csv(out / "individual_seed_oof_predictions.csv", index=False)
    fold = summarize_predictions(oof, ["repeat", "fold", "target"])
    repeat = summarize_predictions(oof, ["repeat", "target"])
    seed_repeat = summarize_predictions(seed_oof, ["repeat", "model_seed", "target"])
    fold.to_csv(out / "fold_metrics.csv", index=False)
    repeat.to_csv(out / "pooled_oof_metrics_by_repeat.csv", index=False)
    seed_repeat.to_csv(out / "individual_seed_pooled_oof_metrics.csv", index=False)
    paired_deltas(fold, ["repeat", "fold", "target"]).to_csv(out / "paired_fold_differences.csv", index=False)
    paired_deltas(seed_repeat, ["repeat", "model_seed", "target"]).to_csv(out / "paired_individual_seed_differences.csv", index=False)
    paired = paired_deltas(repeat, ["repeat", "target"])
    paired.to_csv(out / "paired_repeat_differences.csv", index=False)
    summary = []
    for target in METRIC_TARGETS:
        sub = repeat[repeat.target == target]
        delta = paired[paired.target == target]
        row = {"target": target, "n_repeats": len(delta)}
        for metric in ["MAE", "RMSE", "R2"]:
            for label, mode in [("multi", MULTI), ("single", SINGLE)]:
                v = sub.loc[sub.model == mode, metric]
                row[f"{metric}_{label}_mean"] = v.mean()
                row[f"{metric}_{label}_sd"] = v.std(ddof=1)
            d = delta[f"delta_{metric}_multi_minus_single"]
            row[f"delta_{metric}_mean"] = d.mean()
            row[f"delta_{metric}_sd"] = d.std(ddof=1)
        d = delta["delta_MAE_multi_minus_single"]
        row["multi_MAE_wins"] = int((d < -1e-9).sum())
        row["ties"] = int((d.abs() <= 1e-9).sum())
        row["single_MAE_wins"] = int((d > 1e-9).sum())
        row["MAE_reduction_percent"] = 100 * (row["MAE_single_mean"] - row["MAE_multi_mean"]) / max(row["MAE_single_mean"], 1e-12)
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "reviewer_summary.csv", index=False)

    # Equal-weight summary across primary targets, in fold training SD units.
    primary = oof[oof.target.isin(TARGETS)].copy()
    for model, col in [("multi", "multi_pred"), ("single", "single_pred")]:
        primary[f"normalized_abs_error_{model}"] = (primary[col] - primary.measured).abs() / primary.train_target_sd
    macro = primary.groupby(["repeat", "target"])[["normalized_abs_error_multi", "normalized_abs_error_single"]].mean()
    macro = macro.groupby("repeat").mean().reset_index()
    macro["delta_multi_minus_single"] = macro.normalized_abs_error_multi - macro.normalized_abs_error_single
    macro.to_csv(out / "macro_normalized_MAE_by_repeat.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.2))
    colors = ["#266A9B", "#D28248"]
    for j, (ax, target, label) in enumerate(zip(axes, METRIC_TARGETS, TARGET_LABELS)):
        sub = repeat[repeat.target == target]
        pp = sub.pivot(index="repeat", columns="model", values="MAE")[[MULTI, SINGLE]]
        for vals in pp.to_numpy():
            ax.plot([0, 1], vals, color="#A6A6A6", lw=0.8, alpha=.8, zorder=1)
        ax.bar([0, 1], pp.mean(), color=colors, alpha=.72, width=.58, zorder=0)
        for k in [0, 1]:
            ax.scatter(np.repeat(k, len(pp)), pp.iloc[:, k], s=20, color=colors[k],
                       edgecolor="white", linewidth=.45, zorder=3)
        ax.set_xticks([0, 1], ["Joint", "Separate"])
        ax.set_ylabel("MAE (percentage points)" if target == "QY_%" else "MAE (nm)")
        ax.set_title(f"({chr(97+j)}) {label}", loc="left", fontweight="bold")
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out / "Fig_multi_vs_single_paired_MAE.pdf", bbox_inches="tight")
    fig.savefig(out / "Fig_multi_vs_single_paired_MAE.png", dpi=600, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.2))
    for j, (ax, target, label) in enumerate(zip(axes, METRIC_TARGETS, TARGET_LABELS)):
        d = paired.loc[paired.target == target].sort_values("repeat")
        v = d.delta_MAE_multi_minus_single.to_numpy()
        ax.bar(np.arange(len(v)), v, color=np.where(v <= 0, colors[0], colors[1]))
        ax.axhline(0, color="black", lw=.8)
        ax.set_xticks(np.arange(len(v)), [str(r) for r in d.repeat])
        ax.set_xlabel("CV repeat")
        ax.set_ylabel("ΔMAE (percentage points)" if target == "QY_%" else "ΔMAE (nm)")
        ax.set_title(f"({chr(97+j)}) {label}", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "Fig_paired_delta_MAE.pdf", bbox_inches="tight")
    fig.savefig(out / "Fig_paired_delta_MAE.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("\n=== Reviewer summary (pooled OOF, mean across repeats) ===")
    print(summary[["target", "MAE_multi_mean", "MAE_single_mean", "delta_MAE_mean",
                   "R2_multi_mean", "R2_single_mean", "multi_MAE_wins", "single_MAE_wins"]].round(4).to_string(index=False))
    print("\nNegative delta_MAE favors joint training; positive delta_R2 favors joint training.")


def main():
    cfg = Cfg()
    if cfg.quick_test:
        cfg.epochs = 5
        cfg.folds = 3
        cfg.split_seeds = (42,)
        cfg.model_seeds = (42,)
        cfg.out = str(Path(cfg.out).with_name(Path(cfg.out).name + "_quick_test"))
    if cfg.split not in ("input_group", "pair_group", "random"):
        raise ValueError("Cfg.split must be input_group, pair_group or random.")
    if cfg.device not in ("auto", "cpu", "cuda"):
        raise ValueError("Cfg.device must be auto, cpu or cuda.")
    if cfg.folds < 2 or cfg.epochs < 1 or cfg.batch_size < 1 or cfg.threads < 1:
        raise ValueError("Invalid configuration.")
    if len(set(cfg.split_seeds)) != len(cfg.split_seeds) or len(set(cfg.model_seeds)) != len(cfg.model_seeds):
        raise ValueError("Seeds must not be repeated.")
    torch.set_num_threads(cfg.threads)
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device)
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[DATA] Original dataset: {Path(cfg.data).resolve()}", flush=True)
    print(f"[DATA] Compound SMILES: {Path(cfg.smiles).resolve()}", flush=True)
    print(f"[RUN] Device: {device}; quick_test: {cfg.quick_test}", flush=True)
    df, X, y = prepare_data(cfg, out)
    print(f"[DATA] Eligible complete samples: {len(df)}", flush=True)
    cfg_dict = vars(cfg).copy()
    cfg_dict.update({"device_used": str(device), "n_samples": len(df),
                     "multi_parameters": sum(p.numel() for p in FPProcessNN(3).parameters()),
                     "single_parameters_each": sum(p.numel() for p in FPProcessNN(1).parameters()),
                     "single_parameters_total": 3 * sum(p.numel() for p in FPProcessNN(1).parameters()),
                     "loss": "MSE on fold-training-standardized targets, equal output weight",
                     "optimizer": "AdamW", "test_set_used_for_training": False})
    (out / "run_config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    oof_rows, seed_rows, split_rows, timing = [], [], [], []
    for rep, split_seed in enumerate(cfg.split_seeds, start=1):
        cover = np.zeros(len(df), dtype=int)
        for fold, (tr, te) in enumerate(split_indices(df, cfg, split_seed), start=1):
            cover[te] += 1
            assert not np.intersect1d(tr, te).size
            for col in ["model_input_group", "precursor_pair_group"]:
                overlap = len(set(df.loc[tr, col]) & set(df.loc[te, col]))
                if ((cfg.split == "input_group" and col == "model_input_group") or
                    (cfg.split == "pair_group" and col == "precursor_pair_group")) and overlap:
                    raise RuntimeError(f"Group leakage: {col}")
            for idx in te:
                split_rows.append({"repeat": rep, "split_seed": split_seed, "fold": fold,
                                   "sample_id": int(idx), "source_row": df.loc[idx, "_source_row"],
                                   "n_train": len(tr), "n_test": len(te),
                                   "precursor_pair_group": df.loc[idx, "precursor_pair_group"],
                                   "model_input_group": df.loc[idx, "model_input_group"]})
            print(f"Repeat {rep}/{len(cfg.split_seeds)} | Fold {fold}/{cfg.folds} | train={len(tr)} test={len(te)}", flush=True)
            scaler = StandardScaler().fit(y[tr])
            ys = scaler.transform(y[tr]).astype(np.float32)
            train_x, test_x = tuple(a[tr] for a in X), tuple(a[te] for a in X)
            m_all, s_all = [], []
            for seed in cfg.model_seeds:
                m, mt = train_predict(train_x, ys, test_x, 3, seed, cfg, device)
                s_columns, st = [], []
                for j in range(3):
                    sj, seconds = train_predict(train_x, ys[:, j:j+1], test_x, 1, seed, cfg, device)
                    s_columns.append(sj)
                    st.append(seconds)
                m = scaler.inverse_transform(m)
                s = scaler.inverse_transform(np.concatenate(s_columns, axis=1))
                if not np.isfinite(m).all() or not np.isfinite(s).all():
                    raise FloatingPointError("Nonfinite predictions.")
                m_all.append(m)
                s_all.append(s)
                seed_rows.extend(oof_records(df, te, y, m, s, scaler, rep, fold, seed))
                timing.append({"repeat": rep, "fold": fold, "model_seed": seed,
                               "joint_training_seconds": mt, "separate_training_seconds": sum(st),
                               "separate_Ex_seconds": st[0], "separate_Em_seconds": st[1],
                               "separate_QY_seconds": st[2]})
            oof_rows.extend(oof_records(df, te, y, np.mean(m_all, axis=0),
                                        np.mean(s_all, axis=0), scaler, rep, fold, "ensemble"))
        if not np.all(cover == 1):
            raise RuntimeError("Every sample must occur exactly once per CV repeat.")
        # Save progress after each complete repeat.
        pd.DataFrame(oof_rows).to_csv(out / "ensemble_oof_predictions.csv", index=False)
        pd.DataFrame(seed_rows).to_csv(out / "individual_seed_oof_predictions.csv", index=False)
        pd.DataFrame(split_rows).to_csv(out / "split_manifest.csv", index=False)
        pd.DataFrame(timing).to_csv(out / "training_time.csv", index=False)
    summarize_and_plot(pd.DataFrame(oof_rows), pd.DataFrame(seed_rows), out)
    print(f"\nResults: {out.resolve()}")


if __name__ == "__main__":
    main()
