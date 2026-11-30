#!/bin/bash

basepath=".output/dmercator_benchmark"
for graph_dir in "sd_unif" "sd_caps"; do
    for id in {1..50}; do
        for d in {2..5}; do
            if [ "$graph_dir" = "sd_caps" ] && [ "$d" -gt 3 ]; then
                break
            fi
            full_path="${basepath}/${graph_dir}/${d}d/graph${id}"

            echo python scripts/fit_dmercator.py ${full_path}.txt --dims {2..6}
            for alg in "gd" "radam"; do
                echo python scripts/fit_posterior.py ${full_path}.txt -a ${alg} --dims {2..6} --num-iter 50000 --mle --skip-le
            done
        done
    done
done

basepath=".output/synthetic_case_study"
for alg in "gd" "rgd" "radam" "sgd" "srgd" "sradam"; do
    echo python scripts/fit_posterior.py ${basepath}/mle/graph1000_4D.txt -a ${alg} --dims {2..10} --num-iter 100000 --save-every 1000 --mle --learning-rate-scale 0.1
    mdlgraph=${basepath}/graph1000_4D
    echo python scripts/fit_posterior.py ${mdlgraph}.txt -a ${alg} --dims {2..10} --num-iter 100000 --save-every 1000
    echo python scripts/compute_dl.py ${mdlgraph}.txt ${mdlgraph}-${alg}-fits.json
    echo python scripts/compute_dl.py ${mdlgraph}.txt ${mdlgraph}-parameters.json
done

basepath=".output/community_case_study"
for alg in "gd" "rgd" "radam" "sgd" "srgd" "sradam"; do
    echo python scripts/fit_posterior.py ${basepath}/mle/graph1600_4D.txt -a ${alg} --dims {2..10} --num-iter 100000 --save-every 1000 --mle --learning-rate-scale 0.1
    mdlgraph=${basepath}/graph1600_4D
    echo python scripts/fit_posterior.py ${mdlgraph}.txt -a ${alg} --dims {2..10} --num-iter 100000 --save-every 1000
    echo python scripts/compute_dl.py ${mdlgraph}.txt ${mdlgraph}-${alg}-fits.json
    echo python scripts/compute_dl.py ${mdlgraph}.txt ${mdlgraph}-parameters.json
done

basepath=".output/various_n"
for d in {2..7}; do
    for n in {100..1000..100} 2000 5000 10000; do
        for id in {1..20}; do
            basegraph=${basepath}/${d}d/graph${n}_${id}
            echo python scripts/fit_posterior.py ${basegraph}.txt -a radam --dims {2..10} --num-iter 30000 --skip-le;
            echo python scripts/compute_dl.py ${basegraph}.txt ${basegraph}-radam-fits.json
        done
    done
done

echo python scripts/benchmark.py
