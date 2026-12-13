# rnaseq-differential-expression

Normalisation, differential expression testing, and an honest account of what
the test can and cannot find.

This is a compact, readable implementation rather than a replacement for DESeq2
or edgeR. Its value is that three things usually left implicit are measured here
and reported: what normalisation choice costs you, how many replicates the test
actually needs, and whether the false discovery rate is controlled.

## Normalisation is the step that decides the answer

Dividing by total counts seems natural and is wrong when a handful of genes
dominate the library. Those genes drag every other gene's normalised value down,
manufacturing differential expression that is not there.

The benchmark makes five genes take a growing share of the library in the
treated group only, and nothing else changes:

| Share taken by 5 genes | Method | Precision | False positives |
|---|---|---|---|
| 0% | median-of-ratios | 0.97 | 3 |
| 0% | total-count | 0.97 | 4 |
| 30% | median-of-ratios | 0.93 | 9 |
| 30% | total-count | 0.63 | 81 |
| **60%** | **median-of-ratios** | **0.93** | **9** |
| **60%** | **total-count** | **0.14** | **1,022** |

At 60%, total-count normalisation calls over a thousand genes differentially
expressed that are not. Its *recall* actually goes **up**, to 0.66, which is the
trap: the method looks more sensitive while almost everything it finds is an
artefact of the normalisation. Median-of-ratios is unmoved throughout, because
the median is not shifted by a few enormous genes.

![Normalisation](figures/fig1_normalisation.png)

## How many replicates the test needs

| Replicates per group | Recall | Precision | Genes called |
|---|---|---|---|
| 3 | 0.007 | — | 1 |
| 4 | 0.109 | 0.96 | 21 |
| 6 | 0.434 | 0.96 | 82 |
| 8 | 0.646 | 0.97 | 120 |
| 12 | 0.771 | 0.97 | 144 |

**With three replicates per group this test finds essentially nothing** — one
gene out of roughly 240 truly changed. That is not a defect being hidden; it is
the honest power of a Welch t-test on log counts after FDR correction, and it is
precisely why DESeq2 and edgeR shrink dispersion estimates across genes rather
than estimating each gene's variance from three numbers. If your design has three
replicates, use one of those tools.

Precision is high and flat at 0.96–0.97 across every replicate count. The method
is conservative: what it finds is almost always real, and it misses a great deal.

![Power](figures/fig2_power.png)

## Is the FDR actually controlled?

On eight datasets with no true differential expression at all, the procedure
called **zero** genes significant in every one, against a nominal alpha of 0.05.
It is conservative rather than merely correct, which matches the low recall.

![Null](figures/fig3_null.png)

## Decisions worth knowing about

- **Low-count genes are filtered before testing**, not after. This is not
  cosmetic: testing genes with almost no reads costs power through the
  multiple-testing correction while having no chance of significance. The number
  filtered is reported in every summary.
- **The correction is applied across tested genes only** — the filtered ones were
  never tested, so including them would inflate the denominator.
- **Fold change carries a prior count.** Without it a gene with a zero mean in
  one group gives an infinite fold change that then dominates any ranking by
  effect size.
- **One replicate per group is refused**, with a message saying why: the
  within-group variance is unestimable and a p-value would be meaningless.
- **Welch, not Student.** Group variances are not assumed equal, because they
  rarely are.

## Install and run

```bash
make install
make test        # 28 tests
make figures
```

```bash
rnadge counts.csv design.csv --reference control --summary summary.json
```

```python
from rnadge import filter_low_counts, normalise, differential_expression

kept = filter_low_counts(counts)
res = differential_expression(normalise(kept), groups, reference="control")
print(res.summary())
print(res.significant.head())
```

## Limitations

- **The model is a Welch t-test on log-transformed normalised counts**, not a
  negative binomial GLM. It does not shrink dispersion across genes, which is
  where DESeq2 and edgeR get their power at low replicate counts. The power
  table above is the measured cost of that choice.
- Two groups only. No covariates, batch terms or interaction tests.
- No independent filtering or log-fold-change shrinkage.
- All data in the figures are simulated under a negative binomial model stated
  in `rnadge/simulate.py`. Performance under a different mean-variance
  relationship would differ.

## Licence

MIT. Author: Rita Muriuki ([ORCID 0009-0006-6752-0715](https://orcid.org/0009-0006-6752-0715)).
