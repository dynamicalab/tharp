#!/bin/sh
almagro_radam="
Bible-CO
CElegans-C
Cargoships
EUEmail
Friends-OFF
Friends-ON
Geom-CA
GrQc-CA
Human-M
Human1-C
Human1-P
Human2-C
Human2-P
Human3-C
Human4-C
Human5-C
Human6-C
Jazz-CA
Macaque-C
Mouse-C
Music-CO
URVEmail
USCommute
Wiki-H
"

almagro_sradam="
AstroPh-CA
CondMat-CA
Drosophila-G
EnronEmail
Facebook-H
HepTh-CA
HepTh-CIT
Internet
PGP-Trust
"

ferra="
AMiner_citation_network_2009
Atlas_of_Economic_Complexity_export_network_N774
Atlas_of_Economic_Complexity_export_network_N866
Binary_interactomes_homo_sapiens_2012
Binary_interactomes_musculus_mouse_2012_N537
Binary_interactomes_musculus_mouse_2012_N705
Binary_interactomes_musculus_mouse_2012_N890
Binary_interactomes_various_species_2012
C_elegans_interactomes_2009
C_elegans_interactomes_WI-2004_2009
C_elegans_interactomes_WI-2007_2009
C_elegans_interactomes_genetic_2009
C_elegans_interactomes_scaffold_2009
C_elegans_posterior_nervous_system_male
European_airline_network
FAA_Preferred_Routes_2010
Garfields_citation_networks_2001
Guava_library_dependencies_2012
India_bus_routes_2016_N1009
India_bus_routes_2016_N1087
India_bus_routes_2016_N1103
India_bus_routes_2016_N1554
Ito_core_yeast_interactome_2001
Javax_Java_Jung_AppEngine_dependencies_2010_N1031
Javax_Java_Jung_AppEngine_dependencies_2010_N435
London_Transport_Network
Malaria_var_DBLa_HVR_networks_N291
Malaria_var_DBLa_HVR_networks_N298
Reguly_yeast_interactome_2006
Rogets_Thesaurus_1879
Software_function-callgraphs_AbiWord_2002
Software_function-callgraphs_VTK_2002
US_airport_network_top_500_2002
Uetz_screen_yeast_interactome_2000
WebKB_graphs_1998_N269
WebKB_graphs_1998_N280
WebKB_graphs_1998_N343
World_subways_2009_N209
World_subways_2009_N217
World_subways_2009_N266
World_subways_2009_N299
World_subways_2009_N392
World_subways_2009_N433
Yu_yeast_interactomes_2008_N1647
Yu_yeast_interactomes_2008_N964
"

jankowski="
Add-health
CElegans_2019
FAO-apples
Foxglove
OpenFlights
Polbooks
"

dims=$(seq -s ' ' 2 15)

run() {
    # usage: run <prefix> <algo> <iters> <names...>
    prefix=$1; algo=$2; iters=$3; shift 3
    for name in "$@"; do
        path="$prefix/$name"
        rootdir=".data/${path}"
        echo python scripts/fit_posterior.py "${rootdir}.txt" -a "$algo" \
            --dims $dims --num-iter "$iters" --skip-le
        echo python scripts/compute_dl.py "${rootdir}.txt" "${rootdir}-${algo}-fits.json"
    done
}

# Unquoted $var is intentional below: it splits the lists on whitespace.
run almagro_processed radam  100000 $almagro_radam
run ferra_processed   radam  100000 $ferra
run jankowski_processed radam 100000 $jankowski
run almagro_processed sradam 500000 $almagro_sradam
