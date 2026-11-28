# Caption

**Figure X.** *Conditional decision slices of the frozen symmetric quality-gap
adapter.* Both panels evaluate the already-fitted 15-feature model at its
already-frozen operating threshold; nothing is refitted and no threshold is
reselected. **(a)** Adapter score as a function of cosine similarity under four
quality-conditioned feature profiles, indexed by the absolute brightness gap
|l_a - l_b| at its 10th, 25th, 50th and 75th calibration percentile. While
cosine similarity is swept, the embedding L2 distance and the mean element-wise
embedding product are tied to it by the exact identities d = sqrt(2 - 2s) and
prod_mean = s/512 for L2-normalised 512-D embeddings; the remaining embedding
statistics follow their calibration-conditional medians given s; every other
quality mean and gap is held at its within-slice calibration median. Each curve
spans only the 1st-99th percentile of cosine similarity observed inside its
slice. Filled circles mark the crossing of the frozen threshold at the 1.00%
development-FMR target. **(b)** The cosine crossing s* read from those curves,
for brightness-gap and pair-mean blur profiles, at the same frozen threshold.
Missing points indicate profiles with no threshold crossing within the plotted
cosine range. Curves use calibration-derived feature profiles. These conditional
slices illustrate the frozen model's decision behavior; they do not isolate a
causal effect of an individual quality feature or provide new evidence of
generalization.

# Sentence to place under the figure

With the adapter threshold fixed, the cosine crossing varies across the
evaluated quality-conditioned feature profiles. These conditional slices
illustrate the fitted model's decision behavior rather than a causal effect of
an individual quality feature.

# What this figure does and does not support

Supports: a single fixed threshold on the adapter score does not correspond to
a single fixed threshold on cosine similarity. Across the evaluated profiles the
crossing moves between 0.477 and 0.646, and for some profiles no crossing exists
inside the plotted range.

Does NOT support: that any individual quality feature raises the threshold by
itself. Each slice changes the within-slice medians of the other quality means
and gaps as well, so the curves differ by a whole feature profile, not by one
variable. The plotted range is the 1st-99th percentile of cosine similarity
observed in that slice, so a profile with no crossing is not shown to be
unacceptable at every similarity value that could in principle occur.

# Numbers behind the figure

Frozen threshold tau = 0.874851 at the 1.00% development-FMR target.

Brightness-gap profiles: p10 (|dl| = 4.0) s* = 0.477 | p25 (10.5) s* = 0.509 |
p50 (24.1) s* = 0.620 | p75 (44.7) no crossing | p90 (68.4) no crossing.

Pair-mean blur profiles: p10 (287) s* = 0.561 | p25 (488) s* = 0.602 | p50 (828)
no crossing | p75 (1384) no crossing | p90 (2359) s* = 0.646. The blur series is
not monotone across the evaluated percentiles.

Full per-slice detail, including cosine support bounds and crossing counts, is
in crossings.csv.
