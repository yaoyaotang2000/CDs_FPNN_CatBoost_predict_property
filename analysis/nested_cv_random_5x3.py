from dataclasses import dataclass, asdict
from pathlib import Path
import json
import random
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler

from catboost import CatBoostRegressor

from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdMolDescriptors, Crippen, Lipinski

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from rdkit.Chem import MACCSkeys
from rdkit.Avalon import pyAvalonTools
from typing import Dict, Tuple


TARGETS = ["Ex_max_nm", "Em_max_nm", "QY_%"]
ROW_ID_COL = "initial_row_id"
N_BITS = 256
RADIUS = 2
DEFAULT_REAGENT_1_ML = 15.0

FEATURE_LIST_FILES = {
    "Ex_max_nm": "./cd_catboost_feature_selection/Ex_max_nm_best_top20_feature_list.csv",
    "Em_max_nm": "./cd_catboost_feature_selection/Em_max_nm_best_top35_feature_list.csv",
    "QY_%": "./cd_catboost_feature_selection/QY_%_best_top35_feature_list.csv",
}

FORBIDDEN_FEATURES = {
    "Ex_max_nm", "Em_max_nm", "QY_%", "stoke_shift",
    "Stokes_shift_nm", "stoke_shift_calc_check", "success",
}


@dataclass
class Cfg:
    initial_data_file: str = "./data/output_with_molar_amount_pubchem.xlsx"
    smiles_file: str = "./data/compound_smiles.xlsx"
    output_dir: str = "./nested_cv_random_5x3_maccs_avalon_arch"

    n_splits: int = 5
    n_repeats: int = 1
    inner_folds: int = 3
    cv_seed: int = 42

    nn_epochs: int = 300
    nn_batch_size: int = 32
    nn_lr: float = 2e-3
    nn_weight_decay: float = 1e-4
    nn_patience: int = 30
    nn_grad_clip: float = 1.0

    cb_iterations: int = 2000
    cb_learning_rate: float = 0.05
    cb_depth: int = 4
    cb_l2_leaf_reg: float = 5.0
    cb_random_strength: float = 1.0
    cb_subsample: float = 0.9
    cb_early_stopping_rounds: int = 100

    dpi: int = 300
    # Default: random nested CV only.
    split_methods: tuple = ("random",)
    grouped_repeats: int = 1
    run_leave_one_pair_out: bool = False  # 121 pairs means 121 additional FPNN fits; set False to skip


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    if p.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(p)
    return pd.read_csv(p)


# ---------------------------------------------------------------------------
# Embedded CatBoost feature engineering (copied from the revised 02 workflow)
# ---------------------------------------------------------------------------
def norm_name(value) -> str:
    return str(value).strip().lower()


def safe_div(a, b, eps=1e-8):
    return a / (b + eps)


def ensure_shift_and_success_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "stoke_shift" not in out.columns:
        if "Stokes_shift_nm" in out.columns:
            out["stoke_shift"] = out["Stokes_shift_nm"]
        elif {"Ex_max_nm", "Em_max_nm"}.issubset(out.columns):
            out["stoke_shift"] = out["Em_max_nm"] - out["Ex_max_nm"]
    if "Stokes_shift_nm" not in out.columns and "stoke_shift" in out.columns:
        out["Stokes_shift_nm"] = out["stoke_shift"]
    if "success" in out.columns:
        out["success"] = pd.to_numeric(out["success"], errors="coerce")
    return out


def mol_from_smiles(smiles):
    return None if pd.isna(smiles) else Chem.MolFromSmiles(str(smiles))


def element_count(mol, atomic_num):
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == atomic_num)


def substructure_count(mol, smarts):
    patt = Chem.MolFromSmarts(smarts)
    return 0 if patt is None else len(mol.GetSubstructMatches(patt))


def has_substructure(mol, smarts):
    patt = Chem.MolFromSmarts(smarts)
    return 0 if patt is None else int(mol.HasSubstructMatch(patt))


FG_SMARTS = {
    "fg_hydroxyl": "[OX2H]", "fg_phenol": "c[OX2H]",
    "fg_carboxylic_acid": "[CX3](=O)[OX2H1]", "fg_ester": "[CX3](=O)[OX2][#6]",
    "fg_aldehyde": "[CX3H1](=O)[#6]", "fg_ketone": "[#6][CX3](=O)[#6]",
    "fg_carbonyl_any": "[CX3]=[OX1]", "fg_primary_amine": "[NX3;H2][#6]",
    "fg_secondary_amine": "[NX3;H1]([#6])[#6]",
    "fg_tertiary_amine": "[NX3;H0]([#6])([#6])[#6]",
    "fg_amide": "[NX3][CX3](=[OX1])[#6]",
    "fg_imide_or_urea_like": "[NX3][CX3](=[OX1])[NX3]",
    "fg_nitro": "[$([NX3](=O)=O),$([N+](=O)[O-])]", "fg_nitrile": "[CX2]#N",
    "fg_thiol": "[SX2H]", "fg_sulfide": "[#16X2][#6]",
    "fg_sulfonic_acid": "[SX4](=O)(=O)[OX2H]", "fg_phosphate_like": "P(=O)(O)(O)",
    "fg_aromatic_ring": "a1aaaaa1", "fg_heteroaromatic": "[a;r][n,o,s]",
}


def calc_mol_features(mol, prefix=""):
    if mol is None:
        raise ValueError("RDKit failed to parse a precursor SMILES")
    f = {
        f"{prefix}MolWt": Descriptors.MolWt(mol),
        f"{prefix}ExactMolWt": Descriptors.ExactMolWt(mol),
        f"{prefix}HeavyAtomCount": Descriptors.HeavyAtomCount(mol),
        f"{prefix}NumValenceElectrons": Descriptors.NumValenceElectrons(mol),
        f"{prefix}NumAromaticRings": rdMolDescriptors.CalcNumAromaticRings(mol),
        f"{prefix}NumAliphaticRings": rdMolDescriptors.CalcNumAliphaticRings(mol),
        f"{prefix}NumSaturatedRings": rdMolDescriptors.CalcNumSaturatedRings(mol),
        f"{prefix}NumHAcceptors": Lipinski.NumHAcceptors(mol),
        f"{prefix}NumHDonors": Lipinski.NumHDonors(mol),
        f"{prefix}NumRotatableBonds": Lipinski.NumRotatableBonds(mol),
        f"{prefix}TPSA": rdMolDescriptors.CalcTPSA(mol),
        f"{prefix}MolLogP": Crippen.MolLogP(mol),
        f"{prefix}FractionCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
        f"{prefix}FormalCharge": Chem.GetFormalCharge(mol),
        f"{prefix}RingCount": rdMolDescriptors.CalcNumRings(mol),
        f"{prefix}HeteroAtomCount": rdMolDescriptors.CalcNumHeteroatoms(mol),
        f"{prefix}NumAtoms": mol.GetNumAtoms(),
    }
    counts = {"C": 6, "N": 7, "O": 8, "S": 16, "P": 15}
    vals = {k: element_count(mol, z) for k, z in counts.items()}
    vals["H"] = sum(a.GetTotalNumHs(includeNeighbors=True) for a in mol.GetAtoms())
    for key, value in vals.items():
        f[f"{prefix}{key}_count"] = value
    for key in ["N", "O", "S", "P"]:
        f[f"{prefix}{key}_to_C"] = safe_div(vals[key], vals["C"])
    f[f"{prefix}Hetero_to_C"] = safe_div(
        vals["N"] + vals["O"] + vals["S"] + vals["P"], vals["C"]
    )
    for name, smarts in FG_SMARTS.items():
        f[f"{prefix}{name}_count"] = substructure_count(mol, smarts)
        f[f"{prefix}{name}_has"] = has_substructure(mol, smarts)
    return f


def calc_fp_bits(mol, prefix="", n_bits=N_BITS, radius=RADIUS):
    fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros(n_bits, dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return fp, {f"{prefix}fp_{i}": int(v) for i, v in enumerate(arr)}


def solvent_feature_dict():
    base = {
        "water": (1, 0, 0, 0, 0, 1, 0, 78.5, 100.0, 9.0, 0),
        "ethanol": (0, 1, 0, 0, 0, 1, 0, 24.3, 78.4, 5.2, 0),
        "dimethylformamide": (0, 0, 1, 0, 0, 0, 1, 36.7, 153.0, 6.4, 0),
        "phosphoric acid": (0, 0, 0, 1, 1, 1, 0, 61.0, 158.0, 8.0, 2),
        "sulfuric acid": (0, 0, 0, 1, 1, 1, 0, 100.0, 337.0, 9.5, 3),
    }
    names = ["solv_is_water", "solv_is_alcohol", "solv_is_amide_solvent",
             "solv_is_acid", "solv_is_strong_acid", "solv_is_protic",
             "solv_has_n", "solv_dielectric", "solv_bp_C",
             "solv_polarity_index", "solv_relative_acidity_level"]
    return {k: dict(zip(names, v)) for k, v in base.items()}


def get_solvent_polarity_data():
    return {
        "water": {"dielectric_constant": 80.1, "pi_star": 1.09, "HBD": 1.17, "HBA": 0.47, "ET30": 63.1, "pKa": 15.7, "ORP_mV": 300, "density_g_cm3": 0.997, "specific_heat_J_gK": 4.18, "viscosity_mPa_s": 0.89, "boiling_point_C": 100},
        "dimethylformamide": {"dielectric_constant": 36.7, "pi_star": 0.88, "HBD": 0.00, "HBA": 0.69, "ET30": 43.2, "pKa": 29, "ORP_mV": 200, "density_g_cm3": 0.944, "specific_heat_J_gK": 2.47, "viscosity_mPa_s": 0.92, "boiling_point_C": 153},
        "ethanol": {"dielectric_constant": 24.6, "pi_star": 0.54, "HBD": 0.86, "HBA": 0.75, "ET30": 51.9, "pKa": 15.9, "ORP_mV": 250, "density_g_cm3": 0.789, "specific_heat_J_gK": 2.44, "viscosity_mPa_s": 1.07, "boiling_point_C": 78.37},
        "sulfuric acid": {"dielectric_constant": 83, "pi_star": 1.11, "HBD": 1.22, "HBA": 0.48, "ET30": 64.8, "pKa": 0.0, "ORP_mV": 800, "density_g_cm3": 1.05, "specific_heat_J_gK": 3.6, "viscosity_mPa_s": 1.2, "boiling_point_C": 100},
        "phosphoric acid": {"dielectric_constant": 82, "pi_star": 1.10, "HBD": 1.20, "HBA": 0.47, "ET30": 64.0, "pKa": 1.0, "ORP_mV": 700, "density_g_cm3": 1.03, "specific_heat_J_gK": 3.8, "viscosity_mPa_s": 1.1, "boiling_point_C": 100},
    }


def build_compound_feature_table(df_smiles, n_bits=N_BITS):
    rows, fp_objects = [], {}
    for _, row in df_smiles.iterrows():
        name, smiles = row["compound_name"], row["SMILES"]
        mol = mol_from_smiles(smiles)
        if mol is None:
            warnings.warn(f"Cannot parse SMILES for {name}: {smiles}")
            continue
        features = {"compound_name": name, "compound_key": norm_name(name), "SMILES": smiles}
        features.update(calc_mol_features(mol))
        fp, bits = calc_fp_bits(mol, n_bits=n_bits)
        features.update(bits)
        rows.append(features)
        fp_objects[norm_name(name)] = fp
    return pd.DataFrame(rows), fp_objects


def standardize_candidate_columns(df):
    out = df.copy()
    aliases = {"reagent": "reagent_1", "mass_1": "mass_1_g", "mass_2": "mass_2_g"}
    for old, new in aliases.items():
        if old in out.columns and new not in out.columns:
            out = out.rename(columns={old: new})
    if "Mass1(g)" not in out.columns:
        if "mass_1_g" in out.columns: out["Mass1(g)"] = out["mass_1_g"]
        elif "mass_1_mg" in out.columns: out["Mass1(g)"] = out["mass_1_mg"] / 1000
    if "Mass2(g)" not in out.columns:
        if "mass_2_g" in out.columns: out["Mass2(g)"] = out["mass_2_g"]
        elif "mass_2_mg" in out.columns: out["Mass2(g)"] = out["mass_2_mg"] / 1000
    if "reagent_1_mL" not in out.columns:
        out["reagent_1_mL"] = DEFAULT_REAGENT_1_ML
    required = ["precursor_1", "precursor_2", "reagent_1", "pre_1_mmol",
                "pre_2_mmol", "Mass1(g)", "Mass2(g)", "reagent_1_mL",
                "temperature", "time_h"]
    missing = [c for c in required if c not in out.columns]
    if missing: raise ValueError(f"Input data missing feature-engineering columns: {missing}")
    return out


def add_qy_extra_features(out):
    def col(name, default=0.0):
        return out[name] if name in out.columns else default
    hetero = col("pair_total_N") + col("pair_total_O") + col("pair_total_S") + col("pair_total_P")
    formulas = {
        "qy_pair_total_hetero": hetero,
        "qy_pair_hetero_to_C": hetero / (col("pair_total_C") + 1e-8),
        "qy_acidity_x_temp": col("solv_relative_acidity_level") * col("temperature"),
        "qy_acidity_x_time": col("solv_relative_acidity_level") * col("time_h"),
        "qy_acidity_x_temp_time": col("solv_relative_acidity_level") * col("temp_time"),
        "qy_protic_x_temp_time": col("solv_is_protic") * col("temp_time"),
        "qy_acid_x_pair_total_N": col("solv_relative_acidity_level") * col("pair_total_N"),
        "qy_acid_x_pair_total_O": col("solv_relative_acidity_level") * col("pair_total_O"),
        "qy_acid_x_pair_total_S": col("solv_relative_acidity_level") * col("pair_total_S"),
        "qy_acid_x_pair_total_P": col("solv_relative_acidity_level") * col("pair_total_P"),
        "qy_temp_x_pair_total_hetero": col("temperature") * hetero,
        "qy_time_x_pair_total_hetero": col("time_h") * hetero,
        "qy_temp_time_x_pair_total_hetero": col("temp_time") * hetero,
        "qy_acid_x_pair_N_to_C": col("solv_relative_acidity_level") * col("pair_N_to_C"),
        "qy_acid_x_pair_O_to_C": col("solv_relative_acidity_level") * col("pair_O_to_C"),
        "qy_acid_x_pair_S_to_C": col("solv_relative_acidity_level") * col("pair_S_to_C"),
        "qy_acid_x_pair_P_to_C": col("solv_relative_acidity_level") * col("pair_P_to_C"),
        "qy_acid_x_amine_plus_acid": col("solv_relative_acidity_level") * col("pair_amine_plus_acid"),
        "qy_protic_x_amine_plus_acid": col("solv_is_protic") * col("pair_amine_plus_acid"),
        "qy_temp_x_tanimoto": col("temperature") * col("fp_tanimoto"),
        "qy_time_x_tanimoto": col("time_h") * col("fp_tanimoto"),
        "qy_acid_x_tanimoto": col("solv_relative_acidity_level") * col("fp_tanimoto"),
        "qy_reagent_ratio_x_temp": col("reagent_to_precursor_vol_mass_ratio") * col("temperature"),
        "qy_reagent_ratio_x_time": col("reagent_to_precursor_vol_mass_ratio") * col("time_h"),
        "qy_reagent_ratio_x_hetero": col("reagent_to_precursor_vol_mass_ratio") * hetero,
        "qy_mass_ratio_x_acidity": col("mass_ratio_12") * col("solv_relative_acidity_level"),
        "qy_mmol_ratio_x_acidity": col("pre_mmol_ratio_12") * col("solv_relative_acidity_level"),
    }
    for name, value in formulas.items():
        out[name] = np.asarray(value, dtype=np.float32)
    return out


def build_dataset_features(exp_df, compound_feat_df, fp_objs, has_targets=True):
    exp = standardize_candidate_columns(exp_df)
    exp["precursor_1_key"] = exp["precursor_1"].map(norm_name)
    exp["precursor_2_key"] = exp["precursor_2"].map(norm_name)
    exp["reagent_1_key"] = exp["reagent_1"].map(norm_name)
    out = exp.merge(compound_feat_df.add_prefix("p1_"), left_on="precursor_1_key",
                    right_on="p1_compound_key", how="left")
    out = out.merge(compound_feat_df.add_prefix("p2_"), left_on="precursor_2_key",
                    right_on="p2_compound_key", how="left")
    if out[["p1_SMILES", "p2_SMILES"]].isna().any().any():
        raise ValueError("At least one precursor could not be mapped to compound_smiles.xlsx")

    solvent_map = solvent_feature_dict()
    missing_solvents = sorted(set(out["reagent_1_key"]) - set(solvent_map))
    if missing_solvents:
        raise KeyError(f"Solvents absent from embedded solvent table: {missing_solvents}")
    out = pd.concat([
        out,
        pd.DataFrame([solvent_map[x] for x in out["reagent_1_key"]], index=out.index)
    ], axis=1)

    out["pre_mmol_sum"] = out["pre_1_mmol"] + out["pre_2_mmol"]
    out["pre_mmol_diff_abs"] = (out["pre_1_mmol"] - out["pre_2_mmol"]).abs()
    out["pre_mmol_ratio_12"] = safe_div(out["pre_1_mmol"], out["pre_2_mmol"])
    out["pre_mmol_ratio_21"] = safe_div(out["pre_2_mmol"], out["pre_1_mmol"])
    out["pre1_mmol_frac"] = safe_div(out["pre_1_mmol"], out["pre_mmol_sum"])
    out["pre2_mmol_frac"] = safe_div(out["pre_2_mmol"], out["pre_mmol_sum"])
    out["mass_sum_g"] = out["Mass1(g)"] + out["Mass2(g)"]
    out["mass_diff_abs_g"] = (out["Mass1(g)"] - out["Mass2(g)"]).abs()
    out["mass_ratio_12"] = safe_div(out["Mass1(g)"], out["Mass2(g)"])
    out["mass_ratio_21"] = safe_div(out["Mass2(g)"], out["Mass1(g)"])
    out["reagent_to_precursor_mass_ratio"] = safe_div(out["reagent_1_mL"], out["mass_sum_g"])
    out["reagent_to_precursor_vol_mass_ratio"] = out["reagent_to_precursor_mass_ratio"]
    out["temp_time"] = out["temperature"] * out["time_h"]
    out["temp_over_time"] = safe_div(out["temperature"], out["time_h"])
    out["same_precursor_flag"] = (out["precursor_1_key"] == out["precursor_2_key"]).astype(int)

    descriptor_names = [
        "MolWt", "ExactMolWt", "HeavyAtomCount", "NumValenceElectrons",
        "NumAromaticRings", "NumAliphaticRings", "NumSaturatedRings",
        "NumHAcceptors", "NumHDonors", "NumRotatableBonds", "TPSA", "MolLogP",
        "FractionCSP3", "FormalCharge", "RingCount", "HeteroAtomCount", "NumAtoms",
        "C_count", "H_count", "N_count", "O_count", "S_count", "P_count",
        "N_to_C", "O_to_C", "S_to_C", "P_to_C", "Hetero_to_C",
    ]
    descriptor_names += [f"{name}_{suffix}" for name in FG_SMARTS for suffix in ("count", "has")]
    for name in descriptor_names:
        a, b = out[f"p1_{name}"], out[f"p2_{name}"]
        out[f"pair_sum_{name}"] = a + b
        out[f"pair_absdiff_{name}"] = (a - b).abs()
        out[f"pair_prod_{name}"] = a * b
    for name in ["MolWt", "N_count", "O_count", "S_count", "P_count", "TPSA", "MolLogP"]:
        out[f"pair_ratio12_{name}"] = safe_div(out[f"p1_{name}"], out[f"p2_{name}"])
        out[f"pair_ratio21_{name}"] = safe_div(out[f"p2_{name}"], out[f"p1_{name}"])

    for element in ["N", "O", "S", "P", "C"]:
        out[f"pair_total_{element}"] = out[f"p1_{element}_count"] + out[f"p2_{element}_count"]
    for element in ["N", "O", "S", "P"]:
        out[f"pair_{element}_to_C"] = safe_div(out[f"pair_total_{element}"], out["pair_total_C"])
    out["pair_has_N_and_O"] = ((out["pair_total_N"] > 0) & (out["pair_total_O"] > 0)).astype(int)
    out["pair_has_N_and_S"] = ((out["pair_total_N"] > 0) & (out["pair_total_S"] > 0)).astype(int)
    out["pair_has_N_and_P"] = ((out["pair_total_N"] > 0) & (out["pair_total_P"] > 0)).astype(int)
    out["pair_both_aromatic"] = ((out["p1_fg_aromatic_ring_has"] > 0) & (out["p2_fg_aromatic_ring_has"] > 0)).astype(int)
    out["pair_one_aromatic_one_nonaromatic"] = ((out["p1_fg_aromatic_ring_has"] > 0) ^ (out["p2_fg_aromatic_ring_has"] > 0)).astype(int)
    amine1 = out[["p1_fg_primary_amine_has", "p1_fg_secondary_amine_has", "p1_fg_tertiary_amine_has"]].sum(axis=1) > 0
    amine2 = out[["p2_fg_primary_amine_has", "p2_fg_secondary_amine_has", "p2_fg_tertiary_amine_has"]].sum(axis=1) > 0
    out["pair_amine_plus_acid"] = ((amine1 & (out["p2_fg_carboxylic_acid_has"] > 0)).astype(int) +
                                    (amine2 & (out["p1_fg_carboxylic_acid_has"] > 0)).astype(int))

    tanimoto, intersection, union, xor = [], [], [], []
    for _, row in out.iterrows():
        fp1, fp2 = fp_objs[row["precursor_1_key"]], fp_objs[row["precursor_2_key"]]
        tanimoto.append(DataStructs.TanimotoSimilarity(fp1, fp2))
        a = np.fromiter(fp1.ToBitString(), dtype=np.int8)
        b = np.fromiter(fp2.ToBitString(), dtype=np.int8)
        intersection.append(np.logical_and(a, b).sum())
        union.append(np.logical_or(a, b).sum())
        xor.append(np.logical_xor(a, b).sum())
    out["fp_tanimoto"] = tanimoto
    out["fp_intersection_count"] = intersection
    out["fp_union_count"] = union
    out["fp_xor_count"] = xor
    out = add_qy_extra_features(out)
    if has_targets:
        out["stoke_shift"] = out["Em_max_nm"] - out["Ex_max_nm"]
    return out


def read_feature_list(path: str) -> list[str]:
    table = read_table(path)
    if "feature" not in table.columns:
        raise ValueError(f"Feature-list file must contain column 'feature': {path}")
    cols = list(dict.fromkeys(table["feature"].dropna().astype(str).str.strip()))
    cols = [c for c in cols if c]
    leakage = [c for c in cols if c in FORBIDDEN_FEATURES]
    if leakage:
        raise ValueError(f"Target leakage in {path}: {leakage}")
    return cols


def data_process(df: pd.DataFrame) -> pd.DataFrame:
    """
    对应你 notebook 中 data_process：
    - dropna(Ex_max_nm, Em_max_nm, stoke_shift, QY_%)
    - Em_max_nm: 400~650
    - QY_%: 0~100
    - stoke_shift: 40~180
    """
    df_new = df.dropna(subset=["Ex_max_nm", "Em_max_nm", "Stokes_shift_nm", "QY_%"]).reset_index(drop=True)
    #df_new["Em_max_nm"] = min_max_normalize(df_new["Em_max_nm"], 400, 650)
    #df_new["QY_%"] = min_max_normalize(df_new["QY_%"], 0, 100)
    #df_new["stoke_shift"] = min_max_normalize(df_new["stoke_shift"], 40, 180)
    return df_new

def _fingerprint_to_numpy(fp) -> np.ndarray:
    if hasattr(fp, "GetNumBits"):
        arr = np.zeros((fp.GetNumBits(),), dtype=int)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr
    if hasattr(fp, "ToBitVect"):
        bitvect = fp.ToBitVect()
        arr = np.zeros((bitvect.GetNumBits(),), dtype=int)
        DataStructs.ConvertToNumpyArray(bitvect, arr)
        return arr
    raise ValueError("Unsupported fingerprint type")

@dataclass
class FeaturizerConfig:
    # 指纹维度：你当前用 MACCS(167) + Avalon(nBits=512) => 679
    avalon_nbits: int = 512

    # 描述符归一化尺度（保持与你 notebook 一致）
    desc_div: Tuple[float, ...] = (150.0, 150.0, 50.0, 10.0, 3.0, 10.0, 10.0, 100.0)

    # 反应条件归一化范围（保持与你 notebook 一致）
    temp_min: float = 160.0
    temp_max: float = 220.0
    time_min: float = 4.0
    time_max: float = 8.0

    # 溶剂特征 min/max（你 notebook 是基于 5 种溶剂/酸的范围）
    solvent_min: Tuple[float, ...] = (24.6, 0.54, 0.00, 0.47, 43.2, 0.0, 200.0, 0.789, 2.44, 0.89, 78.37)
    solvent_max: Tuple[float, ...] = (83.0, 1.11, 1.22, 0.75, 64.8, 29.0, 800.0, 1.05, 4.18, 1.20, 153.0)

class CarbonDotFeaturizer:
    def __init__(
        self,
        df_smiles: pd.DataFrame,
        solvent_polarity_data: Dict[str, Dict[str, float]],
        cfg: FeaturizerConfig = FeaturizerConfig(),
    ):
        self.df_smiles = df_smiles.copy()
        self.df_smiles["compound_name"] = self.df_smiles["compound_name"].astype(str)
        self.solvent_polarity_data = {str(k).strip().lower(): v for k, v in solvent_polarity_data.items()}
        self.cfg = cfg

    def _get_smiles(self, name: str) -> str:
        name = str(name)
        hit = self.df_smiles.loc[self.df_smiles["compound_name"] == name, "SMILES"]
        if hit.empty:
            raise ValueError(f"Compound name '{name}' not found in df_smiles")
        return hit.values[0]

    def fingerprints(self, name: str) -> np.ndarray:
        smiles = self._get_smiles(name)
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"RDKit cannot parse SMILES for '{name}'")

        maccs_fp = MACCSkeys.GenMACCSKeys(mol)            # 167
        avalon_fp = pyAvalonTools.GetAvalonFP(mol, nBits=self.cfg.avalon_nbits)  # 512
        combined = np.concatenate([_fingerprint_to_numpy(maccs_fp), _fingerprint_to_numpy(avalon_fp)])
        return combined.astype(np.float32)  # [679]

    def reaction_feat(self, temperature: float, time_h: float) -> torch.Tensor:
        t_norm = (float(temperature) - self.cfg.temp_min) / (self.cfg.temp_max - self.cfg.temp_min)
        time_norm = (float(time_h) - self.cfg.time_min) / (self.cfg.time_max - self.cfg.time_min)
        return torch.tensor([t_norm, time_norm], dtype=torch.float)

    def solvent_feat(self, reagent_1: str) -> torch.Tensor:
        key = str(reagent_1).strip().lower()
        if key not in self.solvent_polarity_data:
            raise KeyError(f"Solvent '{reagent_1}' not found in solvent_polarity_data")
        vals = list(self.solvent_polarity_data[key].values())
        x = torch.tensor(vals, dtype=torch.float)

        min_vals = torch.tensor(self.cfg.solvent_min, dtype=torch.float)
        max_vals = torch.tensor(self.cfg.solvent_max, dtype=torch.float)
        return (x - min_vals) / (max_vals - min_vals)

def load_success1_data(cfg: Cfg) -> pd.DataFrame:
    """Add stable row IDs, filter success=1, then apply property preprocessing."""
    raw = read_table(cfg.initial_data_file).copy()
    if "success" not in raw.columns:
        raise ValueError("Initial dataset must contain a 'success' column.")

    raw[ROW_ID_COL] = np.arange(len(raw), dtype=int)
    raw["success"] = pd.to_numeric(raw["success"], errors="coerce")
    counts = raw["success"].value_counts(dropna=False).to_dict()
    filtered = raw.loc[raw["success"].eq(1)].copy()
    if filtered.empty:
        raise ValueError("No rows with success == 1 were found.")

    filtered = ensure_shift_and_success_columns(filtered)
    processed = data_process(filtered).copy()

    # Some data_process implementations reset or drop metadata. Restore the
    # stable ID only when row order and length are demonstrably unchanged.
    if ROW_ID_COL not in processed.columns:
        if len(processed) != len(filtered):
            raise ValueError(
                "data_process removed rows and did not preserve initial_row_id; "
                "safe alignment cannot be established. Modify data_process to "
                "retain initial_row_id."
            )
        processed[ROW_ID_COL] = filtered[ROW_ID_COL].to_numpy()

    processed = ensure_shift_and_success_columns(processed)
    required = [
        ROW_ID_COL, "precursor_1", "precursor_2", "reagent_1",
        "temperature", "time_h", "pre_1_mmol", "pre_2_mmol", *TARGETS,
    ]
    missing = [c for c in required if c not in processed.columns]
    if missing:
        raise ValueError(f"Processed success=1 data missing columns: {missing}")

    processed = processed.dropna(subset=required).reset_index(drop=True)
    processed[ROW_ID_COL] = processed[ROW_ID_COL].astype(int)
    if processed[ROW_ID_COL].duplicated().any():
        raise ValueError("Duplicated initial_row_id after preprocessing.")

    print(f"Initial rows: {len(raw)}; success counts: {counts}")
    print(f"Usable success=1 property rows: {len(processed)}")
    return processed


class FPProcessDataset(Dataset):
    def __init__(self, df: pd.DataFrame, featurizer):
        self.df = df.reset_index(drop=True)
        self.featurizer = featurizer
        precursors = sorted(
            set(self.df["precursor_1"].astype(str)) |
            set(self.df["precursor_2"].astype(str))
        )
        self.fp_map = {
            p: torch.tensor(featurizer.fingerprints(p), dtype=torch.float32)
            for p in precursors
        }
        reagents = sorted(set(self.df["reagent_1"].astype(str)))
        self.solvent_map = {r: featurizer.solvent_feat(r).float() for r in reagents}

        # Production 02 model uses fixed input dimensions. Fail early if the
        # currently installed model.model featurizer is incompatible.
        if self.fp_map:
            fp_dim = int(next(iter(self.fp_map.values())).numel())
            if fp_dim != 679:
                raise ValueError(
                    f"02 FPNN requires a 679-dimensional fingerprint, got {fp_dim}."
                )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        pre1 = float(r["pre_1_mmol"])
        pre2 = float(r["pre_2_mmol"])
        ratio = pre1 / (pre1 + pre2) if pre1 + pre2 > 0 else 0.5
        global_feat = torch.cat([
            self.solvent_map[str(r["reagent_1"])],
            self.featurizer.reaction_feat(
                float(r["temperature"]), float(r["time_h"])
            ).float(),
            torch.tensor([ratio], dtype=torch.float32),
        ])
        if global_feat.numel() != 14:
            raise ValueError(
                "02 FPNN requires global_feat dimension 14 "
                f"(solvent + reaction + ratio), got {global_feat.numel()}."
            )
        return {
            "fp1": self.fp_map[str(r["precursor_1"])],
            "fp2": self.fp_map[str(r["precursor_2"])],
            "global": global_feat,
            "y": torch.tensor(r[TARGETS].astype(float).to_numpy(), dtype=torch.float32),
            "row_id": int(r[ROW_ID_COL]),
        }


def collate(batch):
    return {
        "fp1": torch.stack([x["fp1"] for x in batch]),
        "fp2": torch.stack([x["fp2"] for x in batch]),
        "global": torch.stack([x["global"] for x in batch]),
        "y": torch.stack([x["y"] for x in batch]),
        "row_id": np.asarray([x["row_id"] for x in batch], dtype=int),
    }


class FingerprintEncoderSmall(nn.Module):
    """Shared precursor encoder; hidden=None means one linear layer."""
    def __init__(self, input_dim=679, hidden=64, latent_dim=32, dropout=0.30):
        super().__init__()
        if hidden is None:
            self.net = nn.Sequential(nn.Linear(input_dim, latent_dim), nn.ReLU())
        else:
            self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(),
                                     nn.Dropout(dropout), nn.Linear(hidden, latent_dim), nn.ReLU())
    def forward(self, x):
        return self.net(x.float())


class ProcessEncoderSmall(nn.Module):
    """Exact 14-to-16 process encoder used in the revised 02 model."""
    def __init__(self, input_dim=14, out_dim=16, dropout=0.10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, out_dim), nn.ReLU(), nn.Dropout(dropout),
        )
    def forward(self, x):
        return self.net(x.float())


class FPProcessNN(nn.Module):
    def __init__(self, hidden=64, latent=32, fusion=64, dropout=0.30):
        super().__init__()
        self.fp_encoder = FingerprintEncoderSmall(679, hidden, latent, dropout)
        self.proc_encoder = ProcessEncoderSmall()
        self.fusion_mlp = nn.Sequential(nn.Linear(2*latent, fusion), nn.GELU(), nn.Dropout(dropout), nn.Linear(fusion, fusion), nn.GELU())
        self.head = nn.Sequential(nn.Linear(fusion+16, fusion), nn.GELU(), nn.Dropout(dropout), nn.Linear(fusion, 3))
    def forward(self, fps_1, fps_2, global_feat):
        a,b = self.fp_encoder(fps_1.float()), self.fp_encoder(fps_2.float())
        z = self.fusion_mlp(torch.cat([a+b, torch.abs(a-b)], dim=-1))
        return self.head(torch.cat([z, self.proc_encoder(global_feat)], dim=-1))


def predict_nn(model, loader, scaler, device) -> np.ndarray:
    model.eval()
    rows = []
    with torch.no_grad():
        for b in loader:
            p = model(
                b["fp1"].to(device), b["fp2"].to(device), b["global"].to(device)
            ).cpu().numpy()
            rows.append(p)
    return scaler.inverse_transform(np.vstack(rows)).astype(np.float32)


def make_catboost_model(seed: int, cfg: Cfg):
    """Exact CatBoost regression settings used by the revised 02 workflow."""
    return CatBoostRegressor(
        loss_function="RMSE", eval_metric="RMSE",
        iterations=cfg.cb_iterations, learning_rate=cfg.cb_learning_rate,
        depth=cfg.cb_depth, l2_leaf_reg=cfg.cb_l2_leaf_reg,
        random_strength=cfg.cb_random_strength, bootstrap_type="Bernoulli",
        subsample=cfg.cb_subsample, grow_policy="SymmetricTree",
        random_seed=seed, verbose=False, allow_writing_files=False,
    )


def metrics(y_true, pred) -> dict[str, float]:
    out = {}
    r2_values = []
    for j, target in enumerate(TARGETS):
        # In LOPPO, most pairs have only one test sample. Per-fold R2 is undefined.
        out[f"{target}_R2"] = (r2_score(y_true[:, j], pred[:, j])
                               if len(y_true) >= 2 else np.nan)
        out[f"{target}_MAE"] = mean_absolute_error(y_true[:, j], pred[:, j])
        out[f"{target}_RMSE"] = np.sqrt(mean_squared_error(y_true[:, j], pred[:, j]))
        r2_values.append(out[f"{target}_R2"])
    out["macro_R2"] = (float(np.nanmean(r2_values))
                       if np.isfinite(r2_values).any() else np.nan)
    return out


def canonical_pair_groups(data: pd.DataFrame) -> np.ndarray:
    """Order-invariant precursor pairs; normalized spelling and whitespace."""
    a = data["precursor_1"].map(norm_name)
    b = data["precursor_2"].map(norm_name)
    if a.eq("nan").any() or b.eq("nan").any() or a.eq("").any() or b.eq("").any():
        raise ValueError("Invalid or missing precursor identity; cannot make groups.")
    return np.array([" || ".join(sorted((x, y))) for x, y in zip(a, b)], dtype=str)


def make_splits(data: pd.DataFrame, groups: np.ndarray, cfg: Cfg):
    """Return (split_method, repeat, fold, train_idx, test_idx).

    Grouped CV: shuffled whole precursor pairs, balanced by their record counts.
    Groups are never split across train and test. No label y is consulted.
    """
    if "random" in cfg.split_methods:
        cv = RepeatedKFold(n_splits=cfg.n_splits, n_repeats=cfg.n_repeats, random_state=cfg.cv_seed)
        for i, (tr, te) in enumerate(cv.split(data)):
            yield "random", i // cfg.n_splits + 1, i % cfg.n_splits + 1, tr, te

    unique, counts = np.unique(groups, return_counts=True)
    if len(unique) < cfg.n_splits and "pair_grouped" in cfg.split_methods:
        raise ValueError(f"Need >= {cfg.n_splits} unique precursor pairs; found {len(unique)}.")
    if "pair_grouped" in cfg.split_methods:
        for repeat in range(1, cfg.grouped_repeats + 1):
            rng = np.random.default_rng(cfg.cv_seed + repeat * 1009)
            # Shuffle first for random tie-breaking, then place largest groups first.
            order = rng.permutation(len(unique))
            order = order[np.argsort(-counts[order], kind="stable")]
            folds, sizes = [[] for _ in range(cfg.n_splits)], np.zeros(cfg.n_splits, dtype=int)
            for i in order:
                j = int(np.argmin(sizes))
                folds[j].append(unique[i]); sizes[j] += int(counts[i])
            for fold, held_out in enumerate(folds, start=1):
                te = np.flatnonzero(np.isin(groups, held_out))
                tr = np.flatnonzero(~np.isin(groups, held_out))
                if len(tr) == 0 or len(te) == 0: raise ValueError("Empty grouped split")
                yield "pair_grouped", repeat, fold, tr, te

    if "leave_one_pair_out" in cfg.split_methods and cfg.run_leave_one_pair_out:
        for fold, group in enumerate(unique, start=1):
            te = np.flatnonzero(groups == group)
            tr = np.flatnonzero(groups != group)
            if len(tr) == 0: raise ValueError("Leave-one-pair-out requires >=2 groups")
            yield "leave_one_pair_out", 1, fold, tr, te



# Nested search: candidate grids are declared before evaluation. Replace with
# the historical search space if available; this is a new, limited grid.
from dataclasses import replace
from sklearn.model_selection import KFold, GroupKFold

NN_GRID = [(64, 32, 64, 0.30), (None, 32, 64, 0.30)]
# tuple: (hidden, latent, fusion, dropout); None = direct 679 -> 32

def architecture_name(arch):
    return "679-32" if arch[0] is None else f"679-{arch[0]}-{arch[1]}"
NN_EPOCH_GRID = (300,)
CB_GRID = [(4,0.05,5.0,2000), (6,0.05,5.0,2000)]
FEATURE_COUNTS = (20,35)
WEIGHTS = (0.3,0.5,0.7)


def full_features(data, cfg):
    compounds = pd.read_excel(cfg.smiles_file, sheet_name='compound')
    cf, fps = build_compound_feature_table(compounds)
    full = build_dataset_features(data.copy(), cf, fps, has_targets=False)
    assert np.array_equal(full[ROW_ID_COL].to_numpy(), data[ROW_ID_COL].to_numpy())
    # Explicit input whitelist: original raw columns other than these are NOT
    # eligible, even if numeric. Generated descriptors are deterministic.
    raw_inputs = {'temperature','time_h','pre_1_mmol','pre_2_mmol','Mass1(g)','Mass2(g)','reagent_1_mL'}
    standardized = standardize_candidate_columns(data)
    generated = set(full.columns) - set(standardized.columns)
    cols = [c for c in full.columns if (c in raw_inputs or c in generated)
            and c not in FORBIDDEN_FEATURES and c != ROW_ID_COL
            and pd.api.types.is_numeric_dtype(full[c])]
    if not cols: raise ValueError('No eligible input features')
    return full[cols].replace([np.inf,-np.inf],np.nan).fillna(0).astype('float32')


def score(y, p):
    return float(r2_score(y,p,multioutput='uniform_average',force_finite=True))


def nn_predict(dataset, tr, te, cfg, seed, arch, epochs):
    # Fixed epoch count selected by inner CV; no test-controlled early stopping.
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    scaler = StandardScaler().fit(dataset.df.iloc[tr][TARGETS].astype(float))
    train = DataLoader(Subset(dataset,list(tr)),batch_size=cfg.nn_batch_size,shuffle=True,collate_fn=collate,num_workers=0)
    test = DataLoader(Subset(dataset,list(te)),batch_size=cfg.nn_batch_size,shuffle=False,collate_fn=collate,num_workers=0)
    net = FPProcessNN(*arch).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=cfg.nn_lr,weight_decay=cfg.nn_weight_decay)
    for _ in range(epochs):
        net.train()
        for b in train:
            yt = torch.tensor(scaler.transform(b['y'].numpy()),dtype=torch.float32,device=device)
            pred = net(b['fp1'].to(device),b['fp2'].to(device),b['global'].to(device))
            loss = F.mse_loss(pred,yt)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),cfg.nn_grad_clip); opt.step()
    return predict_nn(net,test,scaler,device)


def rank_features(X,y,tr,cfg,seed):
    # Supervised ranking separately for each target, using only current fit rows.
    # Drop constant columns using only fit rows.
    cols = X.columns[X.iloc[tr].nunique()>1].tolist()
    if not cols: raise ValueError('No nonconstant features in training fold')
    ranker = make_catboost_model(seed,replace(cfg,cb_iterations=300))
    ranker.fit(X.iloc[tr][cols],y[tr],verbose=False)
    importance = ranker.get_feature_importance()
    return [cols[i] for i in np.argsort(-importance,kind='stable')]


def cb_predict(X,y,tr,te,cfg,seed,params,k,ranking):
    depth,lr,l2,iters=params
    cols=ranking[:k]
    model=make_catboost_model(seed,replace(cfg,cb_depth=depth,cb_learning_rate=lr,cb_l2_leaf_reg=l2,cb_iterations=iters))
    model.fit(X.iloc[tr][cols],y[tr],verbose=False)
    return model.predict(X.iloc[te][cols])


def inner_splits(tr, groups, method, n, seed):
    tr=np.asarray(tr)
    if method=='random':
        splitter=KFold(n_splits=n,shuffle=True,random_state=seed)
        pairs=splitter.split(tr)
    else:
        splitter=GroupKFold(n_splits=n)
        pairs=splitter.split(tr,groups=groups[tr])
    for a,b in pairs:
        yield tr[a],tr[b]


def run_nested(data,dataset,X,cfg,inner_n,out):
    y=data[TARGETS].to_numpy(float); groups=canonical_pair_groups(data)
    preds=[]; choices=[]; audits=[]; searches=[]
    nn_candidates=[(a,e) for a in NN_GRID for e in NN_EPOCH_GRID]
    cb_candidates=[(p,k) for p in CB_GRID for k in FEATURE_COUNTS]
    def save():
        for name,rows in [('oof_predictions',preds),('selected_configurations',choices),('cv_split_audit',audits),('inner_search_scores',searches)]:
            pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    for run,(method,repeat,fold,tr,te) in enumerate(make_splits(data,groups,cfg),1):
        seed=cfg.cv_seed+100*run
        base=dict(method=method,repeat=repeat,fold=fold)
        print(f'Outer {method} repeat={repeat} fold={fold}',flush=True)
        assert not set(tr)&set(te)
        if method!='random': assert not set(groups[tr])&set(groups[te])
        splits=list(inner_splits(tr,groups,method,inner_n,seed))
        loc={idx:i for i,idx in enumerate(tr)}
        nn_oof=np.full((len(nn_candidates),len(tr),3),np.nan)
        cb_oof=np.full((len(cb_candidates),len(tr),3),np.nan)
        def audit(a,b,level,inner_fold):
            audits.append(dict(**base,level=level,inner_fold=inner_fold,n_train=len(a),n_test=len(b),pair_overlap=len(set(groups[a])&set(groups[b])),train_row_ids=';'.join(map(str,data.iloc[a][ROW_ID_COL])),test_row_ids=';'.join(map(str,data.iloc[b][ROW_ID_COL]))))
        audit(tr,te,'outer',0)
        for f,(a,b) in enumerate(splits,1):
            assert not set(a)&set(b) and not (set(a)|set(b))&set(te)
            if method!='random': assert not set(groups[a])&set(groups[b])
            audit(a,b,'inner',f)
            pos=[loc[i] for i in b]; fs=seed+f
            print(f'  Inner fold {f}/{inner_n}',flush=True)
            for i,(arch,epochs) in enumerate(nn_candidates):
                nn_oof[i,pos,:]=nn_predict(dataset,a,b,cfg,fs,arch,epochs)
            for j in range(3):
                ranking=rank_features(X,y[:,j],a,cfg,fs+j)
                for i,(params,k) in enumerate(cb_candidates):
                    cb_oof[i,pos,j]=cb_predict(X,y[:,j],a,b,cfg,fs+j,params,k,ranking)
        assert np.isfinite(nn_oof).all() and np.isfinite(cb_oof).all()
        # Stagewise search: select FPNN by macro R2, CatBoost separately per
        # target, then select the common ensemble weight on inner OOF.
        ns=[score(y[tr],p) for p in nn_oof]; ni=int(np.argmax(ns))
        ci=[]
        for i,value in enumerate(ns): searches.append(dict(**base,stage='FPNN',candidate=architecture_name(nn_candidates[i][0]), epochs=nn_candidates[i][1],target='macro',inner_R2=value))
        for j,t in enumerate(TARGETS):
            cs=[r2_score(y[tr,j],p[:,j]) for p in cb_oof]; ci.append(int(np.argmax(cs)))
            for i,value in enumerate(cs): searches.append(dict(**base,stage='CatBoost',candidate=str(cb_candidates[i]),target=t,inner_R2=value))
        cb_inner=np.column_stack([cb_oof[i,:,j] for j,i in enumerate(ci)])
        ws=[score(y[tr],w*nn_oof[ni]+(1-w)*cb_inner) for w in WEIGHTS]
        w=WEIGHTS[int(np.argmax(ws))]
        for ww,value in zip(WEIGHTS,ws): searches.append(dict(**base,stage='weight',candidate=str(ww),target='macro',inner_R2=value))
        # Freeze every choice before outer predictions. Re-rank only on outer
        # training rows, refit on all of them, and never pass test labels to fit.
        arch,epochs=nn_candidates[ni]
        pn=nn_predict(dataset,tr,te,cfg,seed,arch,epochs)
        pc=np.zeros_like(pn)
        for j,t in enumerate(TARGETS):
            params,k=cb_candidates[ci[j]]
            ranking=rank_features(X,y[:,j],tr,cfg,seed+j)
            pc[:,j]=cb_predict(X,y[:,j],tr,te,cfg,seed+j,params,k,ranking)
            choices.append(dict(**base,target=t,nn_arch=architecture_name(arch),nn_epochs=epochs,cb_params=str(params),requested_features=k,actual_features=len(ranking[:k]),features=';'.join(ranking[:k]),fpnn_weight=w,catboost_weight=1-w,inner_ensemble_macro_R2=max(ws)))
        for name,p in [('FPNN',pn),('CatBoost',pc),('Nested_selected',w*pn+(1-w)*pc),('Fixed_0.5_weight',0.5*pn+0.5*pc)]:
            for i,idx in enumerate(te):
                rec=dict(**base,model=name,initial_row_id=int(data.iloc[idx][ROW_ID_COL]),precursor_pair_group=groups[idx])
                for j,t in enumerate(TARGETS): rec['true_'+t]=y[idx,j]; rec['pred_'+t]=float(p[i,j])
                preds.append(rec)
        save()
    return pd.DataFrame(preds),pd.DataFrame(choices)


def summarize(preds,choices,n,out):
    rows=[]; foldrows=[]
    for keys,g in preds.groupby(['method','repeat','model']):
        assert len(g)==n and g[ROW_ID_COL].nunique()==n
        true=g[['true_'+t for t in TARGETS]].to_numpy(); pred=g[['pred_'+t for t in TARGETS]].to_numpy()
        r=metrics(true,pred); r.update(method=keys[0],repeat=keys[1],model=keys[2])
        r.update({f'Stokes_shift_nm_{m}':v for m,v in [('MAE',mean_absolute_error(true[:,1]-true[:,0],pred[:,1]-pred[:,0])),('RMSE',np.sqrt(mean_squared_error(true[:,1]-true[:,0],pred[:,1]-pred[:,0]))),('R2',r2_score(true[:,1]-true[:,0],pred[:,1]-pred[:,0]))]})
        rows.append(r)
    for keys,g in preds.groupby(['method','repeat','fold','model']):
        r=metrics(g[['true_'+t for t in TARGETS]].to_numpy(),g[['pred_'+t for t in TARGETS]].to_numpy()); r.update(zip(['method','repeat','fold','model'],keys)); foldrows.append(r)
    p=pd.DataFrame(rows); p.to_csv(out/'pooled_oof_by_repeat.csv',index=False)
    pd.DataFrame(foldrows).to_csv(out/'model_fold_metrics.csv',index=False)
    cols=[c for c in p if c.endswith(('_R2','_MAE','_RMSE'))]
    summary=p.groupby(['method','model'])[cols].agg(['mean','std']); summary.columns=['_'.join(c) for c in summary.columns]; summary=summary.reset_index(); summary.to_csv(out/'pooled_oof_summary.csv',index=False)
    long=[]
    for _,r in summary.iterrows():
        for t in TARGETS+['Stokes_shift_nm']:
            for m in ['R2','MAE','RMSE']:
                long.append(dict(method=r.method,model=r.model,target=t,metric=m,mean=r[f'{t}_{m}_mean'],std=r[f'{t}_{m}_std']))
    pd.DataFrame(long).to_csv(out/'origin_pooled_oof_metrics_long.csv',index=False)
    choices.drop_duplicates(['method','repeat','fold']).groupby(['method','fpnn_weight','catboost_weight']).size().rename('count').reset_index().to_csv(out/'ensemble_weight_frequency.csv',index=False)
    print(summary[['method','model','macro_R2_mean','macro_R2_std']].to_string(index=False))


def main():
    # All settings are defined in Cfg and the grids above; no CLI required.
    cfg = Cfg()
    root = Path(__file__).resolve().parent
    cfg.initial_data_file = str(root / cfg.initial_data_file)
    cfg.smiles_file = str(root / cfg.smiles_file)
    cfg.output_dir = str(root / cfg.output_dir)
    print(f"Nested CV: {cfg.split_methods}, outer={cfg.n_repeats} x {cfg.n_splits}, inner={cfg.inner_folds}", flush=True)
    out=Path(cfg.output_dir); out.mkdir(parents=True,exist_ok=True)
    print("FPNN: original MACCS167 + Avalon512; compare 679-64-32 vs 679-32.", flush=True)
    data=load_success1_data(cfg); X=full_features(data,cfg)
    dataset=FPProcessDataset(data,CarbonDotFeaturizer(pd.read_excel(cfg.smiles_file, sheet_name="compound"),get_solvent_polarity_data()))
    (out/'run_config.json').write_text(json.dumps(dict(feature_pipeline="MACCS167 + Avalon512 in original order; original fixed solvent and reaction scaling from supplied model.py",config=asdict(cfg),inner_folds=cfg.inner_folds,NN_GRID=NN_GRID,NN_ARCHITECTURES=[architecture_name(a) for a in NN_GRID],NN_EPOCH_GRID=NN_EPOCH_GRID,CB_GRID=CB_GRID,FEATURE_COUNTS=FEATURE_COUNTS,WEIGHTS=WEIGHTS),indent=2))
    pd.DataFrame({'feature':X.columns}).to_csv(out/'candidate_features.csv',index=False)
    data.to_csv(out/"success1_rows_used.csv", index=False)
    preds,choices=run_nested(data,dataset,X,cfg,cfg.inner_folds,out)
    summarize(preds,choices,len(data),out)

if __name__=='__main__': main()
