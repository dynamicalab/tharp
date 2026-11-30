# Tharp

Tharp implements Riemannian gradient descent algorithm to embed graphs in hyperbolic space.

This repository contains the code of the preprint:

Ariane Lizotte, [Jean-Gabriel Young](https://jgyoung.ca) and [Antoine Allard](https://antoineallard.github.io). "How many dimensions do networks need? A minimum description length approach". [arXiv:2611.36674](https://arxiv.org/abs/2611.36674)

Ariane Lizotte. "dynamicalab/tharp". Zenodo (2026). https://doi.org/10.5281/zenodo.24570672.

## Paper results

To reproduce the results of the paper, run
```sh
bash generate_figures.sh
bash generate_synthetic.sh
bash fit_synthetic.sh
bash fit_empirical.sh
```
Note that upon publication of the manuscript, empirical datasets will shared, the Python module will be added to PyPI and the documentation will be improved.
