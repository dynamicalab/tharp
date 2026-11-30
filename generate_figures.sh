#!/bin/bash

# Required before Fig. 1 (caching of panels i and h)
python results/fig_dmercator_gr.py # Fig. S6
python results/fig_dmercator_cc.py # Fig. S7

python results/fig_props.py mle unif # Fig. 1
python results/fig_props.py mle comm # Fig. S10
python results/fig_mdl.py unif # Fig. 2
python results/fig_mdl.py comm # Fig. S11

python results/fig_effective_dimension.py # Figs. 3 and S12
python results/almagro_vs_mdl.py # Fig. 4 and Table 1
python results/fig_pos_prior.py # Fig. S1
python results/fig_benchmark.py # Fig. S2
python results/loss_curve.py .output/unif_case_study/mle/graph1000_4D{.txt,_steps_{gd,sgd,rgd,srgd,radam,sradam}} --dims {2..10}\
    --save figures/unif_mle_convergence.pdf --mle --gen-file .output/unif_case_study/graph1000_4D-parameters.json # Fig. S3
python results/loss_curve.py .output/unif_case_study/graph1000_4D{.txt,_steps_{gd,sgd,rgd,srgd,radam,sradam}} --dims {2..10}\
    --save figures/unif_mdl_lik_convergence.pdf --mle --gen-file .output/unif_case_study/graph1000_4D-parameters.json # Fig. S4
python results/loss_curve.py .output/unif_case_study/graph1000_4D{.txt,_steps_{gd,sgd,rgd,srgd,radam,sradam}} --dims {2..10}\
    --save figures/unif_mdl_convergence.pdf --gen-file .output/unif_case_study/graph1000_4D-parameters.json # Fig. S5
python results/fig_pos_resolution.py # Fig. S8
python fig_prob_error.py # Fig. S9
