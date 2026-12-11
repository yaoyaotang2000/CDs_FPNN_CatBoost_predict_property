"""Integrated sequential success-filter ablation (original protocol)."""
import argparse
import ast
import json
import os
import sys
import types
from pathlib import Path
import numpy as np
import pandas as pd

# ==================== 1. Configuration (edit in PyCharm) ====================
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_FILE = SCRIPT_DIR / 'output_with_molar_amount_pubchem.xlsx'
NOTEBOOK = Path(r'C:/Users/tangy/Jupyter/new-manuscript/test3 AX_Bo_cycle_optimation.ipynb')
OUTPUT_DIR = SCRIPT_DIR / 'success_ablation_results'
REPEATS = 3  # original connection-test default
BUDGET = 10
INITIAL_SIZE = 20
TASKS = ['Blue', 'Green', 'Yellow', 'Orange']
THRESHOLD = 0.5
BETA = 0.2
SEED = 42

# ==================== 2. Data preparation ====================
def prepare_data(input_file, output_file):
    out_path=Path(output_file).resolve()
    out_path.parent.mkdir(parents=True,exist_ok=True)
    if Path(input_file).resolve()==out_path:
        raise ValueError('Output must not overwrite the original input.')
    d=pd.read_excel(input_file) if Path(input_file).suffix.lower() in ['.xlsx','.xls'] else pd.read_csv(input_file)
    required=['precursor_1','precursor_2','reagent_1','temperature','time_h','pre_1_mmol','pre_2_mmol','Mass1(g)','Mass2(g)','reagent_1_mL']
    for c in required+['success','Ex_max_nm','Em_max_nm','QY_%']:
        if c not in d:raise ValueError('Missing column: '+c)
    source_rows=len(d)
    d['_source_excel_row']=np.arange(len(d))+2
    excluded=d.loc[d.success.isna()].copy()
    excluded_path=out_path.with_name(out_path.stem+'_excluded_missing_success.csv')
    excluded.to_csv(excluded_path,index=False,encoding='utf-8-sig')
    d=d.loc[d.success.notna()].copy().reset_index(drop=True)
    if d.empty:raise ValueError('No labeled rows remain.')
    if d[required+['success']].isna().any().any():raise ValueError('Missing recipes/labels: audit explicitly; no silent row dropping.')
    if not d.success.isin([0,1]).all():raise ValueError('Supply binary observed success labels.')
    o=pd.DataFrame({'id':d['_source_excel_row'],'success':d.success,'Ex_max_nm':d.Ex_max_nm,'Em_max_nm':d.Em_max_nm,'QY':d['QY_%'],'Stokes':d.Em_max_nm-d.Ex_max_nm})
    for c in required:o['x_'+c]=d[c]
    o['x_mass_1_g']=d['Mass1(g)'];o['x_mass_2_g']=d['Mass2(g)']
    q=np.clip(o.QY/100,0,1);st=np.clip((o.Stokes-40)/140,0,1)
    for task,(lo,hi) in dict(Blue=(440,480),Green=(500,540),Yellow=(560,580),Orange=(580,630)).items():
        outside=np.maximum(np.abs(o.Em_max_nm-(lo+hi)/2)-(hi-lo)/2,0)
        o['score_'+task]=np.exp(-outside**2/(2*15**2))*(.7*q+.3*st)
    if not np.isfinite(o.loc[o.success.eq(1),['Ex_max_nm','Em_max_nm','QY']].to_numpy(float)).all():
        raise ValueError('Successful samples require finite Ex, Em and QY measurements.')
    o.to_csv(out_path,index=False,encoding='utf-8-sig')
    print('Input rows:',source_rows)
    print('Excluded missing success labels:',len(excluded))
    print('Saved rows:',len(o),'Success counts:',o.success.value_counts().to_dict())
    print('Output:',out_path)
    print('Excluded-row audit:',excluded_path)
    print('id preserves the original Excel row number (header is row 1).')

    return o

# ==================== 3. Original model adapter ====================
def compile_cell(source, filename):
    tree = ast.parse(source, filename=filename)
    body = [n for n in tree.body if not (
        isinstance(n, ast.If) and '__name__' in ast.unparse(n.test)
    )]
    # Preserve the module docstring, then place every future import before
    # ordinary imports/statements. This retains postponed annotations.
    doc = []
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        doc = [body.pop(0)]
    future = [n for n in body if isinstance(n, ast.ImportFrom) and n.module == '__future__']
    rest = [n for n in body if not (isinstance(n, ast.ImportFrom) and n.module == '__future__')]
    tree.body = doc + future + rest
    ast.fix_missing_locations(tree)
    return compile(tree, filename, 'exec', dont_inherit=True)


def load_cell(index,name, dependencies=None):
    source=''.join(json.loads(NOTEBOOK.read_text(encoding='utf-8'))['cells'][index]['source'])
    code = compile_cell(source, str(NOTEBOOK) + f':cell{index}')
    module=types.ModuleType(name);module.__file__=str(NOTEBOOK);sys.modules[name]=module
    if dependencies is not None:
        # Seed only helpers; this cell's definitions override matching names.
        # Borrowed functions retain their own training-module globals.
        module.__dict__.update({k:v for k,v in vars(dependencies).items()
                                if not k.startswith('__')})
    exec(code,module.__dict__)
    return module

_train=None
_search=None

def predict(X_success_train, success_train, X_property_train, property_train, X_pool, task, seed):
    global _train,_search
    if _train is None:
        training = load_cell(3, 'ablation_training')
        search = load_cell(4, 'ablation_search', dependencies=training)
        # Use the exact feature builders used for fitting, including their
        # transitive constants and helper functions in training globals.
        for helper in ('build_compound_feature_table', 'build_dataset_features'):
            function = getattr(training, helper, None)
            if not callable(function):
                raise RuntimeError(f'Missing training helper: {helper}')
            setattr(search, helper, function)
        _train, _search = training, search
    t,s=_train,_search
    import tempfile,pickle,torch
    from sklearn.preprocessing import StandardScaler
    def raw(x):return x.rename(columns=lambda c:c[2:] if c.startswith('x_') else c).reset_index(drop=True)
    observed=raw(X_success_train);observed['success']=success_train
    prop=raw(X_property_train)
    if len(np.unique(success_train))<2:raise ValueError('Initial observed labels contain one class; use a documented initial split with both classes.')
    if len(prop)<2:raise ValueError('Insufficient successful observations for property fitting.')
    for j,c in enumerate(t.TARGET_NAMES):prop[c]=property_train[:,j]
    prop['success']=1;prop=t.ensure_shift_and_success_columns(prop)
    cfg=t.Cfg();cfg.random_seed=seed
    # Preserve the notebook ensemble seeds and hyperparameters; reset randomness.
    t.set_seed(seed)
    with tempfile.TemporaryDirectory(prefix='success_ablation_') as tmp:
        root=Path(tmp);models=root/'models';dat=root/'data';models.mkdir();dat.mkdir()
        compounds,fp=t.build_compound_feature_table(pd.read_excel(cfg.smiles_path,sheet_name='compound'))
        sf=t.build_dataset_features(observed.drop(columns=['success']),compounds,fp,has_targets=False)
        if len(sf)!=len(observed):raise ValueError('Success feature builder dropped candidates.')
        sf['success']=success_train
        t.train_success_classifier(sf,cfg,models,dat)
        scaler=StandardScaler().fit(prop[t.TARGET_NAMES].to_numpy(float))
        with open(models/'y_scaler.pkl','wb') as f:pickle.dump(scaler,f)
        featurizer=t.CarbonDotFeaturizer(pd.read_excel(cfg.smiles_path),t.get_solvent_polarity_data())
        dataset=t.FPProcessDataset(prop,featurizer,has_y=True)
        for member_seed in cfg.seeds:t.train_one_nn(member_seed,dataset,scaler,cfg,models)
        pf=t.build_dataset_features(prop,compounds,fp,has_targets=True)
        t.train_catboost(pf,cfg,models,dat)
        sc=s.Cfg();sc.run_dir=str(root);sc.smiles_path=cfg.smiles_path;sc.exclude_tested_recipes=False
        sc.use_success_probability=False;sc.use_success_hard_gate=False
        class Predictor(s.EnsemblePredictor):
            def params_to_df(self,params):return pd.DataFrame([params['recipe']])
            def key(self,params):return params['row_key']
        predictor=Predictor(sc)
        if not predictor.success_models or not predictor.success_features:raise RuntimeError('Missing success models; refusing silent P_success=1 fallback.')
        recipes=raw(X_pool);result=[]
        for i,row in recipes.iterrows():
            pred=predictor.score({'recipe':row.to_dict(),'row_key':i},task)
            result.append([pred['P_success'],pred['score_mu'],pred['score_sigma_approx']])
        values=np.asarray(result)
        return dict(p_success=values[:,0],score_mu=values[:,1],score_sigma=values[:,2])

# ==================== 4. Paired ablation ====================
def hv(points):
    p=np.asarray(points,float).reshape(-1,2)
    if not len(p): return 0.0
    p=p[np.argsort(-p[:,0])]; area=0.; highest=0.
    for x,y in p:
        if y>highest: area+=x*(y-highest); highest=y
    return float(area)

def evaluate(data, tasks, out, repeats=30, budget=10, initial=20, threshold=.5, beta=.2, seed=42):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    assert np.isfinite(data.loc[data.success.eq(1),['Ex_max_nm','Em_max_nm']].to_numpy(float)).all()
    assert data.id.is_unique, 'id must be unique'
    assert data.success.isin([0,1]).all(), 'success must be binary and observed'
    assert len(data)>=initial+budget
    features=[c for c in data if c.startswith('x_')]
    if not features: raise ValueError('Supply x_-prefixed predictor columns; exclude outcome-derived features.')
    X=data[features].copy(); y=data.success.to_numpy(int)
    objectives=data[['QY','Stokes']].to_numpy(float)
    if not np.isfinite(objectives[y==1]).all(): raise ValueError('Successful samples require measured objectives.')
    norm=np.clip((objectives-np.array([0,40]))/np.array([100,140]),0,1)
    rows=[];logs=[];rejection=[]
    for ti,task in enumerate(tasks):
        scores=data['score_'+task].to_numpy(float)
        if not np.isfinite(scores[y==1]).all(): raise ValueError('Successful samples require task scores.')
        # Evaluation-only labels; never exposed to the predictor adapter.
        cutoff=np.quantile(scores[y==1],.9)
        high=(y==1)&(scores>=cutoff)
        for rep in range(1,repeats+1):
            run_seed=seed+100003*ti+1009*rep
            initial_idx=np.random.default_rng(run_seed).choice(len(data),initial,replace=False)
            initial_pool=np.setdiff1d(np.arange(len(data)),initial_idx)
            hv0=hv(norm[initial_idx[y[initial_idx]==1]])
            for arm in ['without_filter','weight_only','original_zero_gate','with_filter']:
                labeled=list(initial_idx);pool=list(initial_pool);selected=[];ever_rejected=set()
                for step in range(budget+1):
                    selected_arr=np.array(selected,dtype=int)
                    current=hv(norm[np.array(labeled)[y[labeled]==1]])
                    rows.append(dict(task=task,repeat=rep,arm=arm,step=step,n_selected=len(selected),HV0=hv0,hypervolume=current,hv_gain=current-hv0,hit_rate=np.mean(high[selected_arr]) if selected else np.nan,success_rate=np.mean(y[selected_arr]) if selected else np.nan))
                    if step==budget: break
                    idx=np.array(pool);li=np.array(labeled);ok=li[y[li]==1]
                    # Independent model fits in each arm; identical seed for the same step.
                    prediction=predict(X.iloc[li].copy(),y[li].copy(),X.iloc[ok].copy(),data[['Ex_max_nm','Em_max_nm','QY']].to_numpy(float)[ok].copy(),X.iloc[idx].copy(),task,run_seed+step)
                    ps,mu,sigma=[np.asarray(prediction[k],float).reshape(-1) for k in ['p_success','score_mu','score_sigma']]
                    if any(len(a)!=len(idx) for a in [ps,mu,sigma]): raise ValueError('Prediction lengths differ from pool')
                    if not all(np.isfinite(a).all() for a in [ps,mu,sigma]): raise ValueError('Nonfinite predictions; adapter must handle small/one-class training sets')
                    if np.any((ps<0)|(ps>1)) or np.any(sigma<0): raise ValueError('Invalid score or uncertainty range')
                    reject=ps<threshold
                    high_pool=high[idx];n_high=int(high_pool.sum());n_rej_high=int((reject&high_pool).sum())
                    rejection.append(dict(task=task,repeat=rep,arm=arm,decision_step=step+1,n_pool=len(idx),n_high_available=n_high,n_rejected=int(reject.sum()),n_high_rejected=n_rej_high,high_rejection_rate=n_rej_high/n_high if n_high else np.nan,overall_rejection_rate=reject.mean(),filter_applied=arm=='with_filter',zero_gate_applied=arm=='original_zero_gate'))
                    allowed=~reject if arm=='with_filter' else np.ones(len(idx),bool)
                    if arm=='with_filter': ever_rejected.update(idx[reject].tolist())
                    acquisition=mu+beta*sigma
                    if arm!='without_filter': acquisition=ps*acquisition
                    if arm=='original_zero_gate': acquisition=np.where(reject,0.0,acquisition)
                    for j,candidate in enumerate(idx):
                        logs.append(dict(task=task,repeat=rep,arm=arm,decision_step=step+1,id=data.id.iloc[candidate],p_success=ps[j],score_mu=mu[j],score_sigma=sigma[j],acquisition=acquisition[j],rejected_by_threshold=bool(reject[j]),eligible=bool(allowed[j]),true_success=int(y[candidate]),true_high=bool(high[candidate]),selected=False))
                    if not allowed.any():
                        raise RuntimeError(f'All candidates rejected: {task}, repeat {rep}, step {step+1}. No silent fallback. Change protocol explicitly.')
                    j=int(np.argmax(np.where(allowed,acquisition,-np.inf)));chosen=int(idx[j])
                    logs[-len(idx)+j]['selected']=True
                    selected.append(chosen);labeled.append(chosen);pool.remove(chosen)
    trajectory=pd.DataFrame(rows);trajectory.to_csv(out/'trajectory.csv',index=False)
    final=trajectory[trajectory.step==budget];final.to_csv(out/'final_results.csv',index=False)
    pd.DataFrame(logs).to_csv(out/'candidate_decisions.csv',index=False)
    rej=pd.DataFrame(rejection);rej.to_csv(out/'rejection_by_step.csv',index=False)
    # Initial pool is common: this is the primary, directly comparable rejection audit.
    rej[(rej.decision_step==1)&(rej.arm=='with_filter')].to_csv(out/'initial_high_value_rejection.csv',index=False)
    final.groupby(['task','arm'])[['hit_rate','hv_gain','success_rate']].agg(['mean','std','count']).to_csv(out/'summary.csv')
    pairs=[]
    for metric in ['hit_rate','hv_gain','success_rate']:
        w=final.pivot(index=['task','repeat'],columns='arm',values=metric)
        for a,b in [('original_zero_gate','without_filter'),('original_zero_gate','weight_only'),('with_filter','weight_only'),('with_filter','without_filter'),('weight_only','without_filter')]:
            for (task,rep),r in w.iterrows():
                pairs.append(dict(task=task,repeat=rep,metric=metric,comparison=a+' minus '+b,difference=r[a]-r[b]))
    pd.DataFrame(pairs).to_csv(out/'paired_differences.csv',index=False)
    (out/'settings.json').write_text(json.dumps(dict(repeats=repeats,budget=budget,initial=initial,threshold=threshold,beta=beta,seed=seed,tasks=tasks,features=features,hv_bounds=[[0,100],[40,180]],top_definition='90th percentile of successful samples per task, inclusive ties'),indent=2))
    try:
        import matplotlib.pyplot as plt
        plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','font.size':9})
        fig,axes=plt.subplots(1,3,figsize=(12,4))
        for ax,metric in zip(axes,['hit_rate','hv_gain','success_rate']):
            for ti,task in enumerate(tasks):
                w=final[final.task==task].pivot(index='repeat',columns='arm',values=metric)
                policies=['without_filter','weight_only','original_zero_gate','with_filter']
                for k,arm in enumerate(policies):
                    x=ti+(k-1.5)*.18
                    ax.scatter(np.repeat(x,len(w)),w[arm],s=10,alpha=.6,label=arm if ti==0 else None)
            ax.set_xticks(range(len(tasks)),tasks,rotation=30);ax.set_ylabel(metric.replace('_',' '));ax.spines[['top','right']].set_visible(False)
        axes[0].legend(fontsize=7);fig.tight_layout()
        for ext in ['png','pdf','svg']:fig.savefig(out/('paired_ablation.'+ext),dpi=300)
        plt.close(fig)
    except ImportError: pass


# ==================== 5. Single entry point ====================
def main():
    global NOTEBOOK
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', default=str(INPUT_FILE))
    p.add_argument('--notebook', default=str(NOTEBOOK))
    p.add_argument('--out', default=str(OUTPUT_DIR))
    p.add_argument('--tasks', nargs='+', choices=TASKS, default=TASKS)
    for name, default in [('repeats', REPEATS), ('budget', BUDGET), ('initial', INITIAL_SIZE), ('seed', SEED)]:
        p.add_argument('--'+name, type=int, default=default)
    p.add_argument('--threshold', type=float, default=THRESHOLD)
    p.add_argument('--beta', type=float, default=BETA)
    p.add_argument('--prepare-only', action='store_true', help='Only prepare and audit the input data')
    a = p.parse_args()
    input_path = Path(a.input).resolve()
    output_path = Path(a.out).resolve()
    NOTEBOOK = Path(a.notebook).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f'Input file not found: {input_path}')
    if not a.prepare_only and not NOTEBOOK.is_file():
        raise FileNotFoundError(f'Notebook not found: {NOTEBOOK}. Edit NOTEBOOK or use --notebook.')
    if min(a.repeats, a.budget, a.initial) < 1 or not 0 <= a.threshold <= 1 or a.beta < 0:
        p.error('Positive repeats, budget, initial; threshold in [0,1]; beta >= 0 required.')
    data = prepare_data(input_path, output_path / 'ablation_candidates.csv')
    if a.prepare_only:
        return
    sys.path.insert(0, str(NOTEBOOK.parent))
    os.chdir(NOTEBOOK.parent)
    print('Notebook:', NOTEBOOK, flush=True)
    print('Output:', output_path, flush=True)
    print(f'Tasks={a.tasks}; repeats={a.repeats}; budget={a.budget}; initial={a.initial}', flush=True)
    if a.budget < 10 or a.repeats < 3:
        print('Connection-test settings: do not use as final reviewer benchmark.', flush=True)
    evaluate(data, a.tasks, output_path, a.repeats, a.budget, a.initial, a.threshold, a.beta, a.seed)

if __name__ == '__main__':
    main()
