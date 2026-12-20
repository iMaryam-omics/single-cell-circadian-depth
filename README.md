# When does sequencing depth undermine single-cell time prediction?

**A reproducible, exploratory benchmark on 18,378 mouse liver cells from 10 independent sample libraries (GSE145197).**

## Question

If fewer RNA molecules are captured, can a model still distinguish the time at which a sample was collected? Does an apparently confident prediction remain reliable?

This is a small educational benchmark motivated by the Naef laboratory's work on single-cell circadian inference. It is not a new circadian phase estimator, a reproduction of scRITMO, or an affiliated project. The biological phase and amplitude of individual cells are **not** known in these data. The labels are the four nominal collection Zeitgeber times (ZT0, ZT6, ZT12, ZT18). ZT is time relative to the light-dark schedule, not each cell's measured internal clock.

## Data

Original study: Droin et al., *Space-time logic of liver gene expression*, Nature Metabolism (2021), DOI: [10.1038/s42255-020-00323-1](https://doi.org/10.1038/s42255-020-00323-1). [GEO GSE145197](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE145197), processed UMI count matrices. The ten libraries contain 18,378 nonzero-library cells. Raw counts are retrieved directly from GEO, not redistributed here.

## Design

1. **Independent-sample validation:** leave one complete sample library out, train on the other nine. Random cell splits can leak sample-specific signatures.
2. **Two gene panels:** 20 prespecified clock-associated genes; or these 20 plus 30 genes ranked by a training-library-level, between-time/within-time statistic. Selection is repeated inside each training fold only, using pseudobulk log CPM and an expression prevalence filter. The expanded panel is time-associated, not proof of intrinsic rhythmicity.
3. **Probabilistic classifier:** regularised multinomial logistic regression on log-normalised UMI counts. Training weights equalise times and libraries. It predicts four collection-time probabilities, not a Bayesian posterior for true circadian phase.
4. **Technical stress test:** for the same held-out cells, independently retain 100%, 50%, 25%, or 10% of UMI counts using binomial thinning (five random repeats for each reduced depth). Train at full depth and do not refit after thinning. This emulates reduced molecular capture, not all real sequencing platform effects.
5. **Evaluation:** accuracy, circular mean absolute error in hours, multiclass Brier score (lower is better), and normalised predictive entropy (higher signifies less decisive probabilities). Metrics are averaged across repeats within each sample, then equally across the ten held-out libraries. Dots in the figure are libraries, not independent-cell confidence intervals.

![Measured results](results/depth_benchmark.png)

## Results

| Panel | Retained UMIs | Accuracy | Circular MAE | Brier | Mean entropy |
|---|---:|---:|---:|---:|---:|
| 20 clock-associated genes | 100% | 35.6% | 4.72 h | 0.678 | 0.878 |
| 20 clock-associated genes | 10% | 13.9% | 6.80 h | 0.754 | 0.958 |
| 50 genes (20 + 30 selected within fold) | 100% | 66.6% | 2.30 h | 0.440 | 0.497 |
| 50 genes (20 + 30 selected within fold) | 10% | 34.4% | 4.43 h | 0.802 | 0.654 |

The broader data-driven panel performs better at predicting sampled time at full and reduced depth. But at 10% UMI retention its Brier score is worse than that of the uniform four-class probability baseline (0.75), even though its classification accuracy exceeds the 25% chance baseline. In other words, better classification is not automatically better probability quality. From full depth to 10% depth, entropy rises in all ten libraries for both panels, and collection-time accuracy falls in nine of ten libraries for both panels.

A second caution: the apparent circular dispersion of predicted **collection-time classes** for the 20-gene panel *decreases* from 0.634 to 0.145 at 10% depth, despite the large accuracy loss. A model can collapse into a preferred prediction class under technical degradation; low apparent dispersion cannot demonstrate true cellular synchrony. This is a descriptive pilot observation rather than a biological estimate.

## What this does not establish

- Collection ZT is only a coarse external label; neither true individual phase nor oscillator amplitude was measured here.
- The 10 libraries are the meaningful evaluation units. Cell counts do not constitute independent biological replicates. No significance claim is made from the number of cells.
- This is a retrospective benchmark within one tissue and one dataset. The authors' processed data are used; no independent quality-control validation or cross-study generalisation is established.
- The expanded panel is selected by time-label associations inside each training fold; it may capture preparation or other time-linked differences as well as rhythmic biology.
- UMI thinning does not reproduce every source of real sequencing bias. The probability outputs have not been independently calibrated.
- A natural next step is comparison against continuous phase inference and experimentally measured reporter phases.

## Reproduce

Python 3.12 was used. Run in a clean environment:

```bash
python -m pip install -r requirements.txt
python run_analysis.py --data-dir data --out results
python -m unittest discover -s tests -v
```

The script downloads the 20 MB GEO archive if absent; processing uses the supplied count tables and fixed seed. Data are not committed. `results/sample_manifest.csv` records sample IDs, cell counts and file hashes; `results/fold_genes.csv` records each training-only gene panel; `results/per_sample.csv`, `results/fold_repeats.csv` and `results/summary.csv` contain the numerical results.

## References

- Droin et al. (2021), *Space-time logic of liver gene expression*. [DOI](https://doi.org/10.1038/s42255-020-00323-1); [GSE145197](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE145197).
- Salati et al. (2026), *Inferring circadian phases and quantifying biological desynchrony across single-cell transcriptomes*, bioRxiv preprint. [DOI](https://doi.org/10.64898/2026.03.30.715278); [scRITMO repository](https://github.com/AndreaSalati/scRITMO).

Independent AI-assisted learning pilot prepared for further review and reproduction by Maryam Hoseini. No claim is made that the code was written unaided or that this is a validated method.
