#!/bin/sh

function create_dir() {
    if [ -d "$1" ]; then
        : # output_directory is a directory
    elif [ -f "$1" ]; then
        echo "Error: The output directory \"$1\" is a file." 1>&2
        exit 1
    else
        mkdir -p $1
    fi
}
export JAX_PLATFORMS='cpu' # Run scripts on CPU


# Synthetic graphs of Fig. 3.
fig3_base=".output/various_n"
beta="2.5"
n_graphs="20"
for dim in {2..7}; do
    output_directory="${fig3_base}/${dim}d"
    create_dir "$output_directory"
    for n in {100..1000..100} {5000..20000..5000}; do
        echo "Generating graphs with $n vertices"
        for i in $(seq 1 ${n_graphs}); do
            edgelist_name="$output_directory/graph${n}_${i}.txt"
            if [ ! -f $edgelist_name ]; then
                echo "Generating graph ${i}/${n_graphs}"
                python generate_hd_graph.py $edgelist_name $n $dim -s $i -b $beta -g 2.7 -k 20 --ensure-connected --info
            fi
        done
        echo ""
    done
done


# Extract graph for Figs. 1a-g and 2.
output_directory=".output/unif_case_study"
create_dir "$output_directory/mle"
for suffix in ".txt" "-parameters.json"; do
    cp "${fig3_base}/4d/graph1000_1${suffix}" "${output_directory}/graph1000_4D${suffix}"
    cp "${fig3_base}/4d/graph1000_1${suffix}" "${output_directory}/mle/graph1000_4D${suffix}"
done


# Synthetic graphs for Figs. 1h and S6.
basepath=".output/dmercator_benchmark/sd_unif"
for dim in {2..5}; do
    output_directory="${basepath}/${dim}d"
    create_dir "$output_directory"
    for id in {1..50}; do
        python scripts/generate_sd_graph.py 1000 --dim ${dim} --beta 2.5 --kappa0 8 --average-kappa 13 --ensure-connected --output ${output_directory}/graph${id}.txt --seed ${id}
    done
done

# Synthetic graphs for Figs. 1i and S7.
basepath=".output/dmercator_benchmark/sd_caps"
for dim in {2..3}; do
    output_directory="${dmercator_comm_base}/${dim}d"
    create_dir "$output_directory"
    for id in {1..50}; do
        python scripts/generate_sd_graph.py 1000 --dim ${dim} --beta 2.5 --kappa0 8 --average-kappa 13 --ensure-connected --output ${basepath}/${dim}d/graph${id}.txt --seed ${id}
    done
done

# Synthetic graphs for Figs. S10 and S11.
python scripts/generate_hd_communities.py 4 --beta 2.5 --phi 2.0 --n-per-comm 200 --community-dist 2.3 --seed 2 --output .output/community_case_study/graph1600_4D.txt
for suffix in ".txt" "-parameters.json"; do
    cp .output/community_case_study/graph1600_4D${suffix} .output/community_case_study/mle/graph1600_4D${suffix}
done
