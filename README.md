# CDs_FPNN_CatBoost_predict_property

Code, input data, selected feature lists, analysis outputs, and the Bayesian-optimization notebook for the FPNN–CatBoost carbon-dot property-prediction workflow.

## Repository organization

```text
.
├── analysis/
│   ├── FPNN_model_ablation.py
│   ├── P_success_filter_ablation.py
│   ├── UCB VS  ensemble greedy paird analysised.py
│   ├── analyze_history_pareto_hv.py
│   ├── ax_fpnn_catboost_weight_sensitivity.py
│   ├── ax_fpnn_catboost_weight_sensitivity_beta.py
│   ├── compare_data_success_filter_fpnn_catboost.py
│   ├── compare_random_vs_precursor_grouped_LOPPO.py
│   ├── fp_encoder_dimension_ablation_ensemble.py
│   ├── fpnn_catboost_initial_size_study.py
│   ├── model_single_multi_output.py
│   ├── nested_cv_random_5x3.py
│   └── optimization_strategy_benchmark_compare.py
├── data/
│   ├── compound_smiles.xlsx
│   ├── observed_history.xlsx
│   └── output_with_molar_amount_pubchem.xlsx
├── feature_list/
│   ├── Em_max_nm_best_top35_feature_list.csv
│   ├── Ex_max_nm_best_top20_feature_list.csv
│   ├── QY_%_best_top35_feature_list.csv
│   └── success_classifier_feature_list_selected.csv
├── model/
│   └── model.py
├── results/
│   ├── FPNN_ablation_results/
│   ├── ax_fpnn_catboost_weight_sensitivity_results_alpha/
│   ├── ax_fpnn_catboost_weight_sensitivity_results_beta/
│   ├── compare_random_grouped_LOPPO/
│   ├── data_filter_comparison/
│   ├── fp_encoder_dimension_ablation_results/
│   ├── fp_process_catboost_ensemble_results/
│   ├── fpnn_catboost_initial_size_study/
│   ├── model_single_multi_output/
│   ├── nested_cv_random_5x3/
│   ├── optimization_strategy_benchmark_compare/
│   ├── p_success_ablation_results/
│   └── pareto_hv_results/
├── script/
│   ├── catboost_feature_generate.py
│   └── independent_success_feature_selection.py
└── workflow/
    └── AX_Bo_cycle_optimation.ipynb
```

The `script/` directory contains the feature-generation and feature-selection programs. The `model/` directory contains the FPNN–CatBoost model implementation. Independent validation, ablation, sensitivity, transferability, and optimization-strategy studies are stored in `analysis/`, with their numerical outputs and figures under `results/`. Input experiments and molecular structures are provided in `data/`, selected feature names are archived in `feature_list/`, and the closed-loop Ax/BO workflow is provided in `workflow/AX_Bo_cycle_optimation.ipynb`.

