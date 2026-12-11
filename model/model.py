"""Reusable carbon-dot FPNN + CatBoost ensemble and preprocessing.

Ensemble training and scoring are extracted from reviewer benchmark V2.
BO selection, statistical tests and plotting are intentionally excluded.
CatBoost features are delegated to the original Step-2 script to preserve definitions.

Architecture matches the supplied benchmark. The original data_process and
CarbonDotFeaturizer implementations were not supplied; their feature schema is
reconstructed here and is NOT guaranteed compatible with existing checkpoints.
"""
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Any
import importlib.util
import sys
import random
import warnings
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, MACCSkeys, Descriptors

TARGETS = ['Ex_max_nm', 'Em_max_nm', 'QY_%']
TARGET_NAMES = TARGETS
# Reconstructed 679-D schema: 256 Morgan + 167 MACCS + 256 hashed atom-pair.
FP_DIM = 679
PROCESS_DIM = 14
LATENT_DIM = 80


def read_table(path):
    p = Path(path)
    return pd.read_excel(p) if p.suffix.lower() in ('.xlsx', '.xls') else pd.read_csv(p)


def ensure_shift_and_success_columns(df):
    df = df.copy()
    if all(c in df for c in TARGETS[:2]):
        df['stoke_shift'] = pd.to_numeric(df[TARGETS[1]], errors='coerce') - pd.to_numeric(df[TARGETS[0]], errors='coerce')
        df['Stokes_shift_nm'] = df['stoke_shift']
    if 'success' in df:
        df['success'] = pd.to_numeric(df['success'], errors='coerce')
    return df


def _key(x):
    return str(x).strip().lower()


def data_process(df, *, success_only=False, require_targets=True, compound_smiles=None):
    """Preserve row IDs and all original columns; never fit global statistics.

    Missing molar amounts can be calculated from mass (g) and SMILES-derived MW
    when compound_smiles is supplied. No success labels are inferred.
    """
    out = df.copy()
    for old, new in {'reagent':'reagent_1','mass_1':'mass_1_g','mass_2':'mass_2_g'}.items():
        if old in out and new not in out:
            out = out.rename(columns={old:new})
    mw = {}
    if compound_smiles is not None:
        for _, r in compound_smiles.iterrows():
            mol = Chem.MolFromSmiles(str(r['SMILES']))
            if mol is not None:
                mw[_key(r['compound_name'])] = Descriptors.MolWt(mol)
    for i in (1,2):
        g = f'Mass{i}(g)'
        if g not in out:
            if f'mass_{i}_g' in out:
                out[g] = pd.to_numeric(out[f'mass_{i}_g'], errors='coerce')
            elif f'mass_{i}_mg' in out:
                out[g] = pd.to_numeric(out[f'mass_{i}_mg'], errors='coerce') / 1000
        if g in out and f'mass_{i}_g' not in out:
            out[f'mass_{i}_g'] = out[g]
        mmol = f'pre_{i}_mmol'
        if mmol not in out and g in out and mw:
            out[mmol] = 1000 * pd.to_numeric(out[g], errors='coerce') / out[f'precursor_{i}'].map(lambda x: mw.get(_key(x), np.nan))
    if 'reagent_1_mL' not in out:
        out['reagent_1_mL'] = 15.0
    required = ['precursor_1','precursor_2','reagent_1','pre_1_mmol','pre_2_mmol','temperature','time_h']
    if require_targets:
        required += TARGETS
    missing = [c for c in required if c not in out]
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    for c in ['precursor_1','precursor_2','reagent_1']:
        out[c] = out[c].astype('string').str.strip().replace('', pd.NA)
    for c in ['pre_1_mmol','pre_2_mmol','temperature','time_h',*TARGETS,'Mass1(g)','Mass2(g)','reagent_1_mL']:
        if c in out:
            out[c] = pd.to_numeric(out[c], errors='coerce').replace([np.inf,-np.inf], np.nan)
    out = ensure_shift_and_success_columns(out)
    if success_only:
        if 'success' not in out:
            raise ValueError('success column required for success_only=True')
        out = out.loc[out['success'].eq(1)]
    out = out.dropna(subset=required)
    return out.reset_index(drop=True)


def get_solvent_polarity_data():
    # Values copied from the supplied benchmark, not independently validated.
    keys = ['dielectric_constant','pi_star','HBD','HBA','ET30','pKa','ORP_mV','density_g_cm3','specific_heat_J_gK','viscosity_mPa_s','boiling_point_C']
    rows = {
        'water': [80.1,1.09,1.17,.47,63.1,15.7,300,.997,4.18,.89,100],
        'dimethylformamide': [36.7,.88,0,.69,43.2,29,200,.944,2.47,.92,153],
        'ethanol': [24.6,.54,.86,.75,51.9,15.9,250,.789,2.44,1.07,78.37],
        'sulfuric acid': [83,1.11,1.22,.48,64.8,0,800,1.05,3.6,1.2,100],
        'phosphoric acid': [82,1.10,1.20,.47,64,1,700,1.03,3.8,1.1,100],
    }
    return {k:dict(zip(keys,v)) for k,v in rows.items()}


class CarbonDotFeaturizer:
    """Reconstructed deterministic features; fixed scaling avoids fold leakage."""
    solvent_keys = ('dielectric_constant','pi_star','HBD','HBA','ET30','pKa','ORP_mV','density_g_cm3','specific_heat_J_gK','viscosity_mPa_s','boiling_point_C')
    solvent_scales = np.array([100,2,2,2,100,30,1000,2,5,2,200], dtype=np.float32)
    def __init__(self, smiles, solvent_data=None):
        if not isinstance(smiles, pd.DataFrame):
            smiles = pd.read_excel(smiles)
        self.smiles = {_key(r['compound_name']):str(r['SMILES']) for _,r in smiles.iterrows()}
        self.solvents = {_key(k):v for k,v in (solvent_data or get_solvent_polarity_data()).items()}
        self._cache = {}

    def fingerprints(self, precursor):
        key = _key(precursor)
        if key not in self._cache:
            if key not in self.smiles:
                raise KeyError(f'Unknown precursor: {precursor}')
            mol = Chem.MolFromSmiles(self.smiles[key])
            if mol is None:
                raise ValueError(f'Invalid SMILES for {precursor}')
            fps = [AllChem.GetMorganFingerprintAsBitVect(mol,2,nBits=256), MACCSkeys.GenMACCSKeys(mol), AllChem.GetHashedAtomPairFingerprintAsBitVect(mol,nBits=256)]
            arrays = []
            for fp in fps:
                a = np.zeros(fp.GetNumBits(), dtype=np.float32)
                DataStructs.ConvertToNumpyArray(fp,a)
                arrays.append(a)
            self._cache[key] = np.concatenate(arrays)
        return self._cache[key].copy()

    def solvent_feat(self, reagent):
        key = _key(reagent)
        key = {'dmf':'dimethylformamide','h2o':'water','h2so4':'sulfuric acid','h3po4':'phosphoric acid'}.get(key,key)
        if key not in self.solvents:
            raise KeyError(f'Unknown solvent: {reagent}')
        return torch.tensor(np.array([self.solvents[key][k] for k in self.solvent_keys],dtype=np.float32)/self.solvent_scales)

    def reaction_feat(self, temperature, time_h):
        return torch.tensor([float(temperature)/220., float(time_h)/6.], dtype=torch.float32)


class FPProcessDataset(Dataset):
    def __init__(self, df, featurizer, has_y=True):
        self.df = df.reset_index(drop=True).copy()
        self.has_y = has_y
        self.fp_map = {p:torch.as_tensor(featurizer.fingerprints(p),dtype=torch.float32) for p in set(self.df['precursor_1']) | set(self.df['precursor_2'])}
        self.solvent_map = {r:featurizer.solvent_feat(r).float() for r in set(self.df['reagent_1'])}
        self.featurizer = featurizer
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        a,b = float(r['pre_1_mmol']),float(r['pre_2_mmol'])
        ratio = a/(a+b) if a+b>0 else .5
        fp1,fp2 = self.fp_map[r['precursor_1']],self.fp_map[r['precursor_2']]
        g = torch.cat([self.solvent_map[r['reagent_1']],self.featurizer.reaction_feat(r['temperature'],r['time_h']).float(),torch.tensor([ratio])])
        if fp1.numel()!=FP_DIM or fp2.numel()!=FP_DIM or g.numel()!=PROCESS_DIM:
            raise ValueError('Unexpected fingerprint or process feature dimensions')
        item = {'fps_1':fp1,'fps_2':fp2,'global_feat':g,'row_id':int(r.get('initial_row_id',idx))}
        if self.has_y:
            item['y'] = torch.tensor(r[TARGETS].astype(float).to_numpy(),dtype=torch.float32)
        return item


def collate_fn(batch):
    result = {k:torch.stack([r[k] for r in batch]) for k in ('fps_1','fps_2','global_feat')}
    if 'row_id' in batch[0]:
        result['row_id'] = np.array([r['row_id'] for r in batch],dtype=int)
    if 'y' in batch[0]:
        result['y'] = torch.stack([r['y'] for r in batch])
    # aliases for the other benchmark script
    result.update(fp1=result['fps_1'],fp2=result['fps_2'],**{'global':result['global_feat']})
    return result


collate = collate_fn


class FingerprintEncoderSmall(nn.Module):
    def __init__(self,input_dim=679,latent_dim=32,dropout=.30):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim,128),nn.ReLU(),nn.Dropout(dropout),nn.Linear(128,latent_dim),nn.ReLU())
    def forward(self,x):
        return self.net(x.float())


class ProcessEncoderSmall(nn.Module):
    def __init__(self,input_dim=14,out_dim=16,dropout=.10):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim,out_dim),nn.ReLU(),nn.Dropout(dropout))
    def forward(self,x):
        return self.net(x.float())


class FPProcessNN(nn.Module):
    """Shared precursor encoder, symmetric fusion, multi-output regression."""
    def __init__(self):
        super().__init__()
        self.fp_encoder = FingerprintEncoderSmall()
        self.proc_encoder = ProcessEncoderSmall()
        self.fusion_mlp = nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Dropout(.30),nn.Linear(64,64),nn.GELU())
        self.head = nn.Sequential(nn.Linear(80,64),nn.GELU(),nn.Dropout(.30),nn.Linear(64,3))
    def extract_latent(self,fps_1,fps_2,global_feat):
        f1,f2 = self.fp_encoder(fps_1),self.fp_encoder(fps_2)
        fused = self.fusion_mlp(torch.cat([f1+f2,torch.abs(f1-f2)],dim=-1))
        return torch.cat([fused,self.proc_encoder(global_feat)],dim=-1)
    def forward(self,fps_1,fps_2,global_feat):
        return self.head(self.extract_latent(fps_1,fps_2,global_feat))



# Ensemble configuration and data preparation (V2)
EXPERIMENT_FILE = "./data/output_with_molar_amount_pubchem.xlsx"
SMILES_PATH = "./data/compound_smiles.xlsx"

STEP2_SCRIPT_CANDIDATES = (
    "./02_train_fp_catboost_cycle.py",
    "./02_train_fp_catboost_cycle_success.py",
    "./02_train_fp_catboost_cycle.py",
)

FEATURE_LIST_FILES = {
    "Ex_max_nm": "./cd_catboost_feature_selection/Ex_max_nm_best_top20_feature_list.csv",
    "Em_max_nm": "./cd_catboost_feature_selection/Em_max_nm_best_top35_feature_list.csv",
    "QY_%": "./cd_catboost_feature_selection/QY_%_best_top35_feature_list.csv",
}

TARGET_NAMES = ["Ex_max_nm", "Em_max_nm", "QY_%"]
FORBIDDEN_FEATURES = {
    "Ex_max_nm", "Em_max_nm", "QY_%",
    "stoke_shift", "stoke_shift_calc_check", "Stokes_shift_nm", "success",
}

# Actual BO color definitions. These match the later BO script.
COLOR_WINDOWS = {
    "Blue": (440.0, 480.0),
    "Green": (500.0, 540.0),
    "Yellow": (560.0, 580.0),
    "Orange": (580.0, 630.0),
}

# The BO candidate generator uses 15 mL. Existing experimental rows should keep
# their measured reagent_1_mL. This value is used only when that column is absent.
DEFAULT_REAGENT_1_ML = 15.0

# The actual model uses equal numbers of NN and CatBoost members.
NN_FAMILY_WEIGHT = 0.5
CB_FAMILY_WEIGHT = 0.5

@dataclass
class BenchmarkCfg:
    random_seed: int = 42

    # Paired retrospective benchmark.
    n_repeats: int = 3
    initial_size: int = 20
    budget: int = 10

    # Exact ensemble seeds used in the closed-loop training code.
    seeds: Tuple[int, ...] = (42, 2024, 3407, 777, 1024)

    # Exact FPProcessNN training hyperparameters.
    nn_epochs: int = 60
    nn_lr: float = 2e-3
    nn_weight_decay: float = 1e-4
    nn_batch_size: int = 64
    nn_grad_clip: float = 1.0
    nn_predict_batch_size: int = 512

    # Exact CatBoost family/hyperparameter form.
    cb_iterations: int = 300
    cb_learning_rate: float = 0.05
    cb_depth: int = 4
    cb_l2_leaf_reg: float = 5.0
    cb_random_strength: float = 1.0
    cb_subsample: float = 0.9

    # Actual color BO objective.
    alpha: float = 0.7
    color_softness_nm: float = 15.0
    qy_min_percent: float = 0.0
    qy_max_percent: float = 100.0
    stokes_min_nm: float = 40.0
    stokes_max_nm: float = 180.0
    ucb_beta: float = 0.2

    # Optional global score for supplementary analysis.
    global_qy_weight: float = 0.6
    global_stokes_weight: float = 0.4

    top_quantile: float = 0.10
    property_train_success_only: bool = True
    success_positive_threshold: float = 0.5

    # Statistical/plot settings.
    save_dir: str = "./optimization_strategy_benchmark_compare"
    dpi: int = 300

    # Main reviewer-oriented comparisons.
    strategies: Tuple[str, ...] = (
        "Random",
        "Chemistry_heuristic",
        "CatBoost_greedy",
        "FPProcessNN_greedy",
        "Ensemble_greedy",
        "Ensemble_UCB",
    )

    # Initial-data-size study.
    initial_sizes: Tuple[int, ...] = (20, 40, 60, 80)
    initial_size_repeats: int = 3
    initial_size_budget: int = 5

    # Runtime behavior.
    device: str = "auto"  # "auto", "cpu", or "cuda"
    deterministic_torch: bool = False
    cache_model_predictions_within_repeat: bool = True

def make_cfg(run_mode: str) -> BenchmarkCfg:
    mode = run_mode.strip().lower()
    if mode == "smoke":
        return BenchmarkCfg(
            n_repeats=3,
            initial_size=20,
            budget=10,
            seeds=(42, 2024),
            nn_epochs=60,
            cb_iterations=300,
            initial_size_repeats=2,
            initial_size_budget=10,
        )
    if mode == "standard":
        return BenchmarkCfg(
            n_repeats=20,
            initial_size=20,
            budget=10,
            seeds=(42, 2024, 3407, 777, 1024),
            nn_epochs=300,
            cb_iterations=2000,
            initial_size_repeats=10,
            initial_size_budget=10,
        )
    if mode == "publication":
        return BenchmarkCfg(
            n_repeats=100,
            initial_size=20,
            budget=20,
            seeds=(42, 2024, 3407, 777, 1024),
            nn_epochs=300,
            cb_iterations=2000,
            initial_size_repeats=30,
            initial_size_budget=20,
        )
    raise ValueError("RUN_MODE must be 'smoke', 'standard', or 'publication'.")

def set_seed(seed: int, deterministic_torch: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def resolve_device(cfg: BenchmarkCfg) -> torch.device:
    requested = cfg.device.lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cfg.device='cuda' but CUDA is not available.")
    if requested not in {"cpu", "cuda"}:
        raise ValueError("cfg.device must be 'auto', 'cpu', or 'cuda'.")
    return torch.device(requested)

def load_step2_module():
    selected = None
    for candidate in STEP2_SCRIPT_CANDIDATES:
        p = Path(candidate)
        if p.exists():
            selected = p
            break
    if selected is None:
        raise FileNotFoundError(
            "Cannot find the Step-2 model/feature script. Checked:\n  - "
            + "\n  - ".join(STEP2_SCRIPT_CANDIDATES)
            + "\nPlace this benchmark in the same directory as the Step-2 script, "
              "or edit STEP2_SCRIPT_CANDIDATES."
        )

    spec = importlib.util.spec_from_file_location("cd_step2_model_module", str(selected))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import specification for {selected}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    for name in ("build_compound_feature_table", "build_dataset_features"):
        if not hasattr(module, name):
            raise AttributeError(f"Step-2 script lacks required function: {name}")

    print(f"Using Step-2 feature module: {selected.resolve()}")
    return module, selected

def read_feature_list(path: str) -> List[str]:
    df = read_table(path)
    if "feature" not in df.columns:
        raise ValueError(f"Feature-list file must contain column 'feature': {path}")
    features = list(dict.fromkeys(df["feature"].dropna().astype(str).str.strip().tolist()))
    leakage = [f for f in features if f in FORBIDDEN_FEATURES]
    if leakage:
        raise ValueError(f"Feature list contains target leakage columns: {leakage}")
    if not features:
        raise ValueError(f"No features found in {path}")
    return features

def ensure_shift_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "stoke_shift" not in out.columns:
        if "Stokes_shift_nm" in out.columns:
            out["stoke_shift"] = out["Stokes_shift_nm"]
        elif "Ex_max_nm" in out.columns and "Em_max_nm" in out.columns:
            out["stoke_shift"] = out["Em_max_nm"] - out["Ex_max_nm"]
    if "Stokes_shift_nm" not in out.columns:
        if "stoke_shift" in out.columns:
            out["Stokes_shift_nm"] = out["stoke_shift"]
        elif "Ex_max_nm" in out.columns and "Em_max_nm" in out.columns:
            out["Stokes_shift_nm"] = out["Em_max_nm"] - out["Ex_max_nm"]
    return out

def ensure_recipe_aliases(df: pd.DataFrame) -> pd.DataFrame:
    """Make the historical table compatible with Step-2 feature engineering."""
    out = df.copy()

    if "reagent" in out.columns and "reagent_1" not in out.columns:
        out = out.rename(columns={"reagent": "reagent_1"})

    if "mass_1" in out.columns and "mass_1_g" not in out.columns:
        out = out.rename(columns={"mass_1": "mass_1_g"})
    if "mass_2" in out.columns and "mass_2_g" not in out.columns:
        out = out.rename(columns={"mass_2": "mass_2_g"})

    if "Mass1(g)" not in out.columns:
        if "mass_1_g" in out.columns:
            out["Mass1(g)"] = out["mass_1_g"]
        elif "mass_1_mg" in out.columns:
            out["Mass1(g)"] = pd.to_numeric(out["mass_1_mg"], errors="coerce") / 1000.0
    if "Mass2(g)" not in out.columns:
        if "mass_2_g" in out.columns:
            out["Mass2(g)"] = out["mass_2_g"]
        elif "mass_2_mg" in out.columns:
            out["Mass2(g)"] = pd.to_numeric(out["mass_2_mg"], errors="coerce") / 1000.0

    if "mass_1_g" not in out.columns and "Mass1(g)" in out.columns:
        out["mass_1_g"] = out["Mass1(g)"]
    if "mass_2_g" not in out.columns and "Mass2(g)" in out.columns:
        out["mass_2_g"] = out["Mass2(g)"]

    if "reagent_1_mL" not in out.columns:
        out["reagent_1_mL"] = DEFAULT_REAGENT_1_ML
        warnings.warn(
            f"reagent_1_mL was absent; filled with {DEFAULT_REAGENT_1_ML} mL. "
            "Replace this with measured values if the historical volume varied."
        )

    required = [
                   "precursor_1", "precursor_2", "reagent_1",
                   "pre_1_mmol", "pre_2_mmol", "Mass1(g)", "Mass2(g)",
                   "reagent_1_mL", "temperature", "time_h",
               ] + TARGET_NAMES
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(
            "Historical table is missing columns required by the exact model: "
            f"{missing}"
        )
    return out

class TensorRecipeDataset(Dataset):
    def __init__(
            self,
            fps_1: torch.Tensor,
            fps_2: torch.Tensor,
            global_feat: torch.Tensor,
            y: torch.Tensor,
            indices: Sequence[int],
    ):
        self.fps_1 = fps_1
        self.fps_2 = fps_2
        self.global_feat = global_feat
        self.y = y
        self.indices = np.asarray(indices, dtype=int)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        i = int(self.indices[idx])
        return {
            "fps_1": self.fps_1[i],
            "fps_2": self.fps_2[i],
            "global_feat": self.global_feat[i],
            "y": self.y[i],
        }

@dataclass
class ModelDataBundle:
    df: pd.DataFrame
    y: np.ndarray
    fps_1: torch.Tensor
    fps_2: torch.Tensor
    global_feat: torch.Tensor
    cb_X: Dict[str, np.ndarray]
    cb_feature_names: Dict[str, List[str]]
    space_X: np.ndarray
    chemistry_heuristic: np.ndarray

def compute_chemistry_heuristic(feature_df: pd.DataFrame, recipe_df: pd.DataFrame) -> np.ndarray:
    """
    Transparent chemistry-inspired baseline. It does not use Ex, Em, QY, Stokes,
    predictions, or any target-derived feature. It is not labeled as a human
    expert; a genuine chemist baseline should be prospectively preregistered.
    """
    n = len(feature_df)

    def numeric(name: str, default: float = 0.0) -> np.ndarray:
        if name not in feature_df.columns:
            return np.full(n, default, dtype=float)
        return pd.to_numeric(feature_df[name], errors="coerce").fillna(default).values.astype(float)

    def minmax(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        span = np.nanmax(v) - np.nanmin(v)
        if not np.isfinite(span) or span < 1e-12:
            return np.zeros_like(v)
        return (v - np.nanmin(v)) / span

    hetero = (
            numeric("pair_total_N")
            + numeric("pair_total_O")
            + numeric("pair_total_S")
            + numeric("pair_total_P")
    )
    aromatic = numeric("pair_sum_NumAromaticRings")
    amine_acid = numeric("pair_amine_plus_acid")
    tanimoto_diversity = 1.0 - np.clip(numeric("fp_tanimoto"), 0.0, 1.0)

    temp = pd.to_numeric(recipe_df["temperature"], errors="coerce").fillna(0).values.astype(float)
    time_h = pd.to_numeric(recipe_df["time_h"], errors="coerce").fillna(0).values.astype(float)
    pre1 = pd.to_numeric(recipe_df["pre_1_mmol"], errors="coerce").fillna(0).values.astype(float)
    pre2 = pd.to_numeric(recipe_df["pre_2_mmol"], errors="coerce").fillna(0).values.astype(float)
    frac = np.divide(pre1, pre1 + pre2, out=np.full_like(pre1, 0.5), where=(pre1 + pre2) > 0)
    balanced_ratio = 1.0 - np.clip(np.abs(frac - 0.5) / 0.5, 0.0, 1.0)

    temp_n = minmax(temp)
    time_n = minmax(time_h)
    temp_mid = 1.0 - np.abs(temp_n - 0.5) * 2.0
    time_mid = 1.0 - np.abs(time_n - 0.5) * 2.0

    score = (
            1.5 * minmax(hetero)
            + 1.0 * minmax(aromatic)
            + 0.8 * minmax(amine_acid)
            + 0.5 * tanimoto_diversity
            + 0.8 * balanced_ratio
            + 0.5 * temp_mid
            + 0.3 * time_mid
    )
    return score.astype(float)

def load_and_prepare_data(cfg: BenchmarkCfg, *, experiment_file=None, smiles_path=None, feature_list_files=None, step2_module=None, featurizer_cls=None, data_processor=None) -> ModelDataBundle:
    # Optional injection permits use of the original preprocessing implementation.
    step2, step2_path = load_step2_module() if step2_module is None else (step2_module, "provided module")
    experiment_file = experiment_file or EXPERIMENT_FILE
    smiles_path = smiles_path or SMILES_PATH
    feature_list_files = feature_list_files or FEATURE_LIST_FILES
    featurizer_cls = featurizer_cls or CarbonDotFeaturizer
    data_processor = data_processor or data_process

    raw = read_table(experiment_file)
    raw = ensure_shift_columns(raw)
    processed = data_processor(raw).reset_index(drop=True)
    processed = ensure_shift_columns(processed)
    processed = ensure_recipe_aliases(processed)

    # Keep only rows with complete measured targets and recipe fields.
    required = [
                   "precursor_1", "precursor_2", "reagent_1",
                   "temperature", "time_h", "pre_1_mmol", "pre_2_mmol",
                   "Mass1(g)", "Mass2(g)", "reagent_1_mL",
               ] + TARGET_NAMES
    processed = processed.dropna(subset=required).reset_index(drop=True)

    if cfg.property_train_success_only and "success" in processed.columns:
        success = pd.to_numeric(processed["success"], errors="coerce")
        mask = success >= cfg.success_positive_threshold
        if int(mask.sum()) >= cfg.initial_size + cfg.budget:
            processed = processed.loc[mask].reset_index(drop=True)
        else:
            warnings.warn(
                "Too few success=1 rows for the requested benchmark; all measured rows are used."
            )

    if len(processed) < cfg.initial_size + cfg.budget:
        raise ValueError(
            f"Usable rows={len(processed)}, but initial_size+budget="
            f"{cfg.initial_size + cfg.budget}."
        )

    # Exact NN input pipeline.
    smiles_df = pd.read_excel(smiles_path)
    featurizer = featurizer_cls(smiles_df, get_solvent_polarity_data())

    precursor_names = sorted(
        set(processed["precursor_1"].astype(str))
        | set(processed["precursor_2"].astype(str))
    )
    fp_map = {
        p: torch.tensor(featurizer.fingerprints(p), dtype=torch.float32)
        for p in precursor_names
    }
    reagent_names = sorted(set(processed["reagent_1"].astype(str)))
    solvent_map = {r: featurizer.solvent_feat(r).float() for r in reagent_names}

    fps1_rows: List[torch.Tensor] = []
    fps2_rows: List[torch.Tensor] = []
    global_rows: List[torch.Tensor] = []

    for _, row in processed.iterrows():
        p1 = str(row["precursor_1"])
        p2 = str(row["precursor_2"])
        reagent = str(row["reagent_1"])
        pre1 = float(row["pre_1_mmol"])
        pre2 = float(row["pre_2_mmol"])
        ratio = pre1 / (pre1 + pre2) if (pre1 + pre2) > 0 else 0.5

        s_feat = solvent_map[reagent]
        r_feat = featurizer.reaction_feat(row["temperature"], row["time_h"]).float()
        g = torch.cat([s_feat, r_feat, torch.tensor([ratio], dtype=torch.float32)])

        fps1_rows.append(fp_map[p1])
        fps2_rows.append(fp_map[p2])
        global_rows.append(g)

    fps_1 = torch.stack(fps1_rows)
    fps_2 = torch.stack(fps2_rows)
    global_feat = torch.stack(global_rows)

    if fps_1.shape[1] != 679:
        raise ValueError(
            f"FPProcessNN expects fingerprint dimension 679, got {fps_1.shape[1]}. "
            "Check CarbonDotFeaturizer and the compound SMILES table."
        )
    if global_feat.shape[1] != 14:
        raise ValueError(
            f"FPProcessNN expects process/global dimension 14, got {global_feat.shape[1]}. "
            "Check solvent_feat(), reaction_feat(), and precursor ratio construction."
        )

    y = processed[TARGET_NAMES].astype(float).values.astype(np.float32)

    # Exact CatBoost feature engineering from the supplied Step-2 script.
    try:
        smiles_compound = pd.read_excel(smiles_path, sheet_name="compound")
    except Exception:
        smiles_compound = pd.read_excel(smiles_path)

    compound_feat_df, fp_objs = step2.build_compound_feature_table(smiles_compound)
    feature_df = step2.build_dataset_features(
        processed.copy(), compound_feat_df, fp_objs, has_targets=True
    )

    if len(feature_df) != len(processed):
        raise ValueError(
            f"CatBoost feature rows ({len(feature_df)}) do not match processed rows "
            f"({len(processed)})."
        )

    cb_X: Dict[str, np.ndarray] = {}
    cb_feature_names: Dict[str, List[str]] = {}

    for target in TARGET_NAMES:
        features = read_feature_list(feature_list_files[target])
        missing = [c for c in features if c not in feature_df.columns]
        if missing:
            raise ValueError(
                f"CatBoost feature table lacks selected features for {target}: {missing[:30]}"
            )
        X_df = feature_df[features].copy()
        for col in features:
            X_df[col] = pd.to_numeric(X_df[col], errors="coerce").fillna(0.0)
        cb_X[target] = X_df.values.astype(np.float32)
        cb_feature_names[target] = features

    # A leakage-free representation for space filling: union of selected CB inputs.
    union_features = list(dict.fromkeys(
        cb_feature_names["Ex_max_nm"]
        + cb_feature_names["Em_max_nm"]
        + cb_feature_names["QY_%"]
    ))
    space_df = feature_df[union_features].copy()
    for col in union_features:
        space_df[col] = pd.to_numeric(space_df[col], errors="coerce").fillna(0.0)
    space_X = space_df.values.astype(np.float32)

    chemistry_heuristic = compute_chemistry_heuristic(feature_df, processed)

    print(f"Prepared {len(processed)} historical recipes.")
    print(f"NN fingerprint dimension: {fps_1.shape[1]}")
    print(f"NN process/global dimension: {global_feat.shape[1]}")
    print("CatBoost selected feature counts: " + ", ".join(
        f"{t}={len(cb_feature_names[t])}" for t in TARGET_NAMES
    ))
    print(f"Step-2 source: {step2_path}")

    return ModelDataBundle(
        df=processed,
        y=y,
        fps_1=fps_1,
        fps_2=fps_2,
        global_feat=global_feat,
        cb_X=cb_X,
        cb_feature_names=cb_feature_names,
        space_X=space_X,
        chemistry_heuristic=chemistry_heuristic,
    )

def train_fpnn_ensemble(
        bundle: ModelDataBundle,
        labeled_idx: Sequence[int],
        cfg: BenchmarkCfg,
        device: torch.device,
) -> Tuple[List[FPProcessNN], StandardScaler]:
    labeled_idx = np.asarray(labeled_idx, dtype=int)
    y_train = bundle.y[labeled_idx].astype(np.float32)
    y_scaler = StandardScaler().fit(y_train)

    dataset = TensorRecipeDataset(
        bundle.fps_1,
        bundle.fps_2,
        bundle.global_feat,
        torch.tensor(bundle.y, dtype=torch.float32),
        labeled_idx,
    )

    models: List[FPProcessNN] = []
    for seed in cfg.seeds:
        set_seed(int(seed), cfg.deterministic_torch)
        model = FPProcessNN().to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.nn_lr,
            weight_decay=cfg.nn_weight_decay,
        )
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        loader = DataLoader(
            dataset,
            batch_size=min(cfg.nn_batch_size, max(1, len(dataset))),
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0,
            generator=generator,
        )

        for _ in range(cfg.nn_epochs):
            model.train()
            for batch in loader:
                y_scaled = y_scaler.transform(
                    batch["y"].numpy().astype(np.float32)
                ).astype(np.float32)

                pred = model(
                    batch["fps_1"].to(device),
                    batch["fps_2"].to(device),
                    batch["global_feat"].to(device),
                )
                target = torch.tensor(y_scaled, dtype=torch.float32, device=device)
                loss = F.mse_loss(pred, target)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.nn_grad_clip)
                optimizer.step()

        model.eval()
        models.append(model)

    return models, y_scaler

def predict_fpnn_members(
        models: Sequence[FPProcessNN],
        y_scaler: StandardScaler,
        bundle: ModelDataBundle,
        pool_idx: Sequence[int],
        cfg: BenchmarkCfg,
        device: torch.device,
) -> np.ndarray:
    pool_idx = np.asarray(pool_idx, dtype=int)
    fp1 = bundle.fps_1[pool_idx]
    fp2 = bundle.fps_2[pool_idx]
    glob = bundle.global_feat[pool_idx]

    member_predictions: List[np.ndarray] = []
    for model in models:
        chunks: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(pool_idx), cfg.nn_predict_batch_size):
                end = start + cfg.nn_predict_batch_size
                pred_scaled = model(
                    fp1[start:end].to(device),
                    fp2[start:end].to(device),
                    glob[start:end].to(device),
                ).detach().cpu().numpy()
                chunks.append(pred_scaled)
        pred_scaled_all = np.concatenate(chunks, axis=0)
        pred = y_scaler.inverse_transform(pred_scaled_all)
        member_predictions.append(pred.astype(np.float32))

    return np.stack(member_predictions, axis=0)  # [seed, pool, 3]

def make_catboost_model(cfg: BenchmarkCfg, random_seed: int) -> CatBoostRegressor:
    from catboost import CatBoostRegressor
    return CatBoostRegressor(
        loss_function="RMSE",
        eval_metric="RMSE",
        iterations=cfg.cb_iterations,
        learning_rate=cfg.cb_learning_rate,
        depth=cfg.cb_depth,
        l2_leaf_reg=cfg.cb_l2_leaf_reg,
        random_strength=cfg.cb_random_strength,
        bootstrap_type="Bernoulli",
        subsample=cfg.cb_subsample,
        grow_policy="SymmetricTree",
        random_seed=int(random_seed),
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )

def train_predict_catboost_members(
        bundle: ModelDataBundle,
        labeled_idx: Sequence[int],
        pool_idx: Sequence[int],
        cfg: BenchmarkCfg,
) -> np.ndarray:
    labeled_idx = np.asarray(labeled_idx, dtype=int)
    pool_idx = np.asarray(pool_idx, dtype=int)

    target_member_predictions: List[np.ndarray] = []
    for target_index, target in enumerate(TARGET_NAMES):
        X_all = bundle.cb_X[target]
        X_train = X_all[labeled_idx]
        X_pool = X_all[pool_idx]
        y_train = bundle.y[labeled_idx, target_index]

        predictions_this_target: List[np.ndarray] = []
        for seed_index, seed in enumerate(cfg.seeds):
            # Exact Step-2 convention: seed + 1000 * model index.
            model_seed = int(seed) + 1000 * seed_index
            model = make_catboost_model(cfg, model_seed)
            model.fit(X_train, y_train, verbose=False)
            pred = np.asarray(model.predict(X_pool), dtype=np.float32)
            predictions_this_target.append(pred)

        target_member_predictions.append(
            np.stack(predictions_this_target, axis=0)
        )

    # [target, seed, pool] -> [seed, pool, target]
    return np.stack(target_member_predictions, axis=-1).astype(np.float32)

@dataclass
class PredictionSet:
    nn_members: np.ndarray  # [seed, pool, 3]
    cb_members: np.ndarray  # [seed, pool, 3]
    ensemble_members: np.ndarray  # [2*seed, pool, 3]
    nn_mean: np.ndarray
    nn_std: np.ndarray
    cb_mean: np.ndarray
    cb_std: np.ndarray
    ensemble_mean: np.ndarray
    ensemble_std: np.ndarray

def train_predict_exact_ensemble(
        bundle: ModelDataBundle,
        labeled_idx: Sequence[int],
        pool_idx: Sequence[int],
        cfg: BenchmarkCfg,
        device: torch.device,
) -> PredictionSet:
    nn_models, y_scaler = train_fpnn_ensemble(bundle, labeled_idx, cfg, device)
    nn_members = predict_fpnn_members(
        nn_models, y_scaler, bundle, pool_idx, cfg, device
    )
    cb_members = train_predict_catboost_members(
        bundle, labeled_idx, pool_idx, cfg
    )

    if nn_members.shape != cb_members.shape:
        raise ValueError(
            f"NN and CatBoost member prediction shapes differ: "
            f"{nn_members.shape} vs {cb_members.shape}. "
            "The exact 0.5/0.5 implementation requires equal member counts."
        )

    ensemble_members = np.concatenate([nn_members, cb_members], axis=0)
    nn_mean = nn_members.mean(axis=0)
    nn_std = nn_members.std(axis=0)
    cb_mean = cb_members.mean(axis=0)
    cb_std = cb_members.std(axis=0)
    ensemble_mean = ensemble_members.mean(axis=0)
    ensemble_std = ensemble_members.std(axis=0)

    # Numerical verification of Ensemble_mean_0p5NN_0p5CB.
    expected = NN_FAMILY_WEIGHT * nn_mean + CB_FAMILY_WEIGHT * cb_mean
    if not np.allclose(ensemble_mean, expected, atol=1e-5, rtol=1e-5):
        raise RuntimeError("Concatenated-member mean does not equal 0.5NN + 0.5CB.")

    # Free GPU model memory after predictions are created.
    del nn_models
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return PredictionSet(
        nn_members=nn_members,
        cb_members=cb_members,
        ensemble_members=ensemble_members,
        nn_mean=nn_mean,
        nn_std=nn_std,
        cb_mean=cb_mean,
        cb_std=cb_std,
        ensemble_mean=ensemble_mean,
        ensemble_std=ensemble_std,
    )

def fixed_minmax(x: np.ndarray, lower: float, upper: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if upper <= lower:
        raise ValueError(f"Invalid bounds: lower={lower}, upper={upper}")
    return np.clip((x - lower) / (upper - lower), 0.0, 1.0)

def color_fit_array(
        em: np.ndarray,
        lower: float,
        upper: float,
        softness_nm: float,
) -> np.ndarray:
    em = np.asarray(em, dtype=float)
    center = 0.5 * (lower + upper)
    half_width = 0.5 * (upper - lower)
    outside = np.maximum(np.abs(em - center) - half_width, 0.0)
    return np.exp(-(outside ** 2) / (2.0 * softness_nm ** 2))

def observed_true_score(
        y: np.ndarray,
        task_name: str,
        cfg: BenchmarkCfg,
) -> np.ndarray:
    ex = y[:, 0].astype(float)
    em = y[:, 1].astype(float)
    qy = y[:, 2].astype(float)
    stokes = em - ex

    qy_score = fixed_minmax(qy, cfg.qy_min_percent, cfg.qy_max_percent)
    stokes_score = fixed_minmax(stokes, cfg.stokes_min_nm, cfg.stokes_max_nm)

    if task_name == "GLOBAL":
        return (
                cfg.global_qy_weight * qy_score
                + cfg.global_stokes_weight * stokes_score
        )

    lower, upper = COLOR_WINDOWS[task_name]
    fit = color_fit_array(em, lower, upper, cfg.color_softness_nm)
    return fit * (
            cfg.alpha * qy_score
            + (1.0 - cfg.alpha) * stokes_score
    )

def predicted_score_mu_sigma(
        pred_mean: np.ndarray,
        pred_std: np.ndarray,
        task_name: str,
        cfg: BenchmarkCfg,
) -> Tuple[np.ndarray, np.ndarray]:
    ex = pred_mean[:, 0].astype(float)
    em = pred_mean[:, 1].astype(float)
    qy = pred_mean[:, 2].astype(float)
    ex_std = pred_std[:, 0].astype(float)
    em_std = pred_std[:, 1].astype(float)
    qy_std = pred_std[:, 2].astype(float)

    stokes = em - ex
    stokes_std = np.sqrt(ex_std ** 2 + em_std ** 2)

    qy_score = fixed_minmax(qy, cfg.qy_min_percent, cfg.qy_max_percent)
    stokes_score = fixed_minmax(stokes, cfg.stokes_min_nm, cfg.stokes_max_nm)

    qy_std_norm = qy_std / max(
        cfg.qy_max_percent - cfg.qy_min_percent, 1e-8
    )
    stokes_std_norm = stokes_std / max(
        cfg.stokes_max_nm - cfg.stokes_min_nm, 1e-8
    )

    if task_name == "GLOBAL":
        score_mu = (
                cfg.global_qy_weight * qy_score
                + cfg.global_stokes_weight * stokes_score
        )
        score_sigma = (
                cfg.global_qy_weight * qy_std_norm
                + cfg.global_stokes_weight * stokes_std_norm
        )
        return score_mu, score_sigma

    lower, upper = COLOR_WINDOWS[task_name]
    fit = color_fit_array(em, lower, upper, cfg.color_softness_nm)
    score_mu = fit * (
            cfg.alpha * qy_score
            + (1.0 - cfg.alpha) * stokes_score
    )
    score_sigma = fit * (
            cfg.alpha * qy_std_norm
            + (1.0 - cfg.alpha) * stokes_std_norm
    )
    return score_mu, score_sigma

def predict_ucb(predictions: PredictionSet, task_name: str, cfg: BenchmarkCfg):
    """Return the V2 acquisition score without performing candidate selection."""
    mu, sigma = predicted_score_mu_sigma(predictions.ensemble_mean, predictions.ensemble_std, task_name, cfg)
    return mu + cfg.ucb_beta * sigma


def _self_test():
    net = FPProcessNN().eval()
    with torch.no_grad():
        x1, x2, g = torch.zeros(2, 679), torch.zeros(2, 679), torch.zeros(2, 14)
        assert net.extract_latent(x1, x2, g).shape == (2, 80)
        assert net(x1, x2, g).shape == (2, 3)
    print("Architecture test passed; parameters:", sum(p.numel() for p in net.parameters()))


if __name__ == "__main__":
    _self_test()
