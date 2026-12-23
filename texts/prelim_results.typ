#import "dataset_tables.typ": split-table, classes-table
#import "experiment_tables.typ": perturbation-table, hyperparam-table
#import "scale_tables.typ": clean-scale-table, noise-scale-table, asr-sensor-table, burst-figure, asr-sensor-figure
#import "asr_table.typ": asr-table, asr-axis-table, collapse-table, sensor-limit-table
#import "param_figures.typ": alpha-sensor-figure, beta-sensor-figure, beta-model-figure, axes-model-figure, alpha-trees-figure, alpha-acc-figure, beta-trees-figure, beta-acc-figure, beta-symmetry-figure, sweep-acc-figure, sweep-gyro-figure, beta-axis-figure, offset-figure, sweep-limit-acc-figure, sweep-limit-gyro-figure

== Preliminary Results
=== _Blind perturbations to UCI smartphone recognition dataset_

=== Dataset

We use the UCI smartphone activity dataset: 30 volunteers, aged 19--48, recorded with a Samsung Galaxy S II while walking, sitting, standing, etc. The task is to classify the activity from the accelerometer and gyroscope signals (3 axes each). Recordings are divided into windows of 2.56 s (128 samples) with 50% overlap.

This gives 10,929 windows, on average 364 per subject (range 295--434). The official split is:

#split-table

The classes are listed in @tab:classes.

#classes-table

== Model Training

To avoid conclusions specific to one model, we trained neural networks on the raw sequences and tabular models on features from our own pipeline, which closely replicates the one of the dataset authors.

We trained on the official training set and chose hyperparameters on a validation set. @tab:clean-test reports performance on the _unperturbed_ test data. Cross-validation results are available upon request; we omit them for brevity and because they also use test subjects for evaluation.

#include "clean_test_table.typ"

Most classical models outperformed the neural networks, possibly because of the small number of observations and the richness of the authors' features.

== Perturbations

We then perturbed the raw test data with $alpha$-stable noise, varying tail heaviness $alpha$ (from 2 to 0.5 in steps of 0.25) and skewness $beta in {-1, -0.8, -0.6, 0, 0.6, 0.8, 1}$. Location $mu$ was fixed at 0. Scale $gamma$ was fixed at 1 in the main grid and varied in a separate sweep (see #link(<sec:scale>)[_Effect of the noise scale_]). The case $beta = 0$ (symmetric noise) was added afterwards with the same burst positions and random numbers; averages over $beta$, such as those in @tab:asr, use only the six non-zero values.

We perturbed either a single axis or a pair of axes of the same sensor. This could be extended to all three axes, or to attacks _across_ sensors. @tab:perturbation gives the full setup.

#perturbation-table

@tab:asr summarises the results on the attacked windows ("hit windows"). We repeated the experiment 10 times with new burst positions and noise values. The confidence intervals in the table reflect the choice of test subjects; those in @fig:axes-model[Figures] @fig:beta-symmetry[to] reflect only the 10 repetitions.

#asr-table

Although worse on clean data, the neural models trained on raw data were on average more robust than any tabular model. The MLP trained on tabular features suffered as much as the SVMs and logistic regression, suggesting that the features are a big part of the problem. The tree-based models are the exception: they use the same features, but were only slightly less robust than the CNN and GRU. The GRU depends strongly on the training seed (SD of 3.9 points), so its lead over the CNN is uncertain.

These averages hide large differences between axes (@tab:asr-axis in the appendix). The tree-based models are vulnerable mainly on the accelerometer X axis: 66% ASR for the random forest, against 25% on Y and 28% on Z.

@tab:collapse shows where the errors go. On the accelerometer the RBF SVM assigns practically every attacked window to "walking downstairs", whatever the $alpha$. Its ASR cannot rise above about 87%, because the remaining 13% of windows really are "walking downstairs". Logistic regression and the linear SVM also reach their ceiling at $alpha = 0.5$, but their errors are spread over more classes.

#collapse-table

=== Effect of $alpha$ and $beta$ at $gamma = 1$

@fig:axes-model[Figures] @fig:beta-model[and] show the attack success rate (ASR) as a function of $alpha$ and $beta$; each line fixes one parameter and varies the other.

As expected, heavier tails (smaller $alpha$) led to more errors across models and sensors. When the accelerometer is attacked, ASR is already high for the tabular models at almost any $alpha$. Gyroscope attacks do much less damage at moderate $alpha$. They approach the accelerometer only at extreme values such as 0.5, and only for the SVMs, logistic regression, the feature MLP, and the CNN. The GRU is the exception, being more vulnerable to gyroscope attacks at every $alpha$, while the tree-based models are barely affected by them.

#axes-model-figure

@fig:alpha-trees zooms in on the tree-based models. For accelerometer attacks at $beta = 1$, going from $alpha = 2$ to $alpha = 0.5$ raises ASR from 43% to 61% for the random forest and from 33% to 52% for XGBoost. For gyroscope attacks it rises only from 4.5% to about 6% and from 5.5% to 7.4%, respectively.

#alpha-trees-figure

@fig:alpha-acc zooms in on the four models most affected by accelerometer attacks. Averaged over $beta$, the same change in $alpha$ raises ASR from 72% to 85% for the linear SVM, from 78% to 84% for the feature MLP, and from 79% to 85% for logistic regression. The RBF SVM starts at 85% and gains only about 1 percentage point: it is already at its ceiling, so this does not mean that it is insensitive to $alpha$ (see #link(<sec:scale>)[_Effect of the noise scale_]).

#alpha-acc-figure

More skewness (larger $|beta|$) also increased ASR, but less than $alpha$ did. Going from $|beta| = 0.6$ to $|beta| = 1$ adds at most 5 percentage points when averaged over $alpha < 2$, and about 11 points in the most extreme case (the CNN at $alpha = 0.5$ under gyroscope attack).

#beta-model-figure

@fig:beta-trees zooms in on the tree-based models. For accelerometer attacks at $alpha = 0.5$, the random forest reaches 61% ASR at $beta = 1$ but only 52% at $beta = -1$; for XGBoost the values are 52% and 46%. For gyroscope attacks the two sides are nearly identical.

#beta-trees-figure

For the four models most affected by accelerometer attacks (@fig:beta-acc), the curves are close to symmetric in $beta$.

#beta-acc-figure

@fig:beta-symmetry checks this symmetry directly, as the ASR at $+|beta|$ minus the ASR at $-|beta|$. The sign of $beta$ makes practically no difference for the RBF SVM, logistic regression, and the feature MLP (within 1 percentage point), and little for the linear SVM (under 2 points). For the other four models, positive $beta$ is more harmful on the accelerometer, by up to 11 points for the CNN, 9 to 10 for the random forest, and 6 to 7 for XGBoost and the GRU. On the gyroscope, the tree-based models are symmetric, while negative $beta$ is more harmful for the CNN (up to 4 points) and the GRU (up to 10 points). Averaged over $alpha < 2$, these differences had the same sign in all 10 repetitions. On the accelerometer, positive $beta$ was more harmful to these four models for each of the 9 test subjects.

#beta-symmetry-figure

The effect also depends on the axis (@fig:beta-axis in the appendix). For the CNN, positive $beta$ is more harmful on the accelerometer X axis (+19 points) but less harmful on Y (−6) and Z (−2).

=== Why the sign of $beta$ matters

The accelerometer also measures gravity, so a constant shift can look like a change of orientation. Skewed noise contains such a shift, but also one-sided spikes. To separate the two, we split the noise of each burst into its median (_offset_) and the remainder (_spikes_), and applied each part alone.

#offset-figure

Both parts contribute (@fig:offset). On lying windows with noise on axis X, removing the offset shrinks the gap between positive and negative $beta$ by 37 to 48%, depending on the model, but does not remove it. The offset alone also produces a gap, of 7 to 19 points. A constant shift is therefore only part of the explanation. The split is not perfect, however: one-sided spikes still shift the mean of the burst, so we cannot say exactly how much is due to apparent orientation.

=== Effect of the noise scale <sec:scale>

With $gamma = 1$, the tabular models did badly under accelerometer attacks even with Gaussian noise (85% ASR for the RBF SVM). The noise was simply too large: 24% of the perturbed accelerometer samples lie beyond the sensor range with Gaussian noise, and almost 40% at $alpha = 1$ (@tab:noise-scale, @fig:burst). For the gyroscope the noise was much more realistic.

#noise-scale-table

#burst-figure

We therefore repeated the experiment with $gamma = k dot sigma_c$, where $sigma_c$ is the standard deviation of the clean channel $c$ over the training subjects, for $k in {0.1, 0.3, 1, 3, 10}$. Here $k$ is only our unit of measurement; we do not assume that the attacker knows $sigma_c$. The earlier $gamma = 1$ corresponds to $k approx 2.5$ to $2.7$ on the accelerometer and $1.7$ to $2.8$ on the gyroscope. The sweep covers all values of $alpha$ and $beta$ on the six single axes, with 3 repetitions. Unless stated otherwise, results are averaged over $beta = plus.minus 0.6, plus.minus 0.8, plus.minus 1$; the Gaussian case ($alpha = 2$) does not depend on $beta$.

#sweep-acc-figure

#sweep-gyro-figure

At smaller scales, $alpha$ matters a great deal (@fig:sweep-acc[Figures] @fig:sweep-gyro[and]). At $k = 0.3$ on the accelerometer, going from $alpha = 2$ to $alpha = 0.5$ raises the ASR of the RBF SVM from 3% to 70%; at $k = 3$ the same change adds only 1 point. The scale at which a model is neither untouched nor destroyed differs:

- *SVMs, logistic regression and feature MLP:* $k approx 0.3$ to $1$ on the accelerometer, $1$ to $3$ on the gyroscope.
- *Random forest and XGBoost:* $k approx 1$ to $3$ on the accelerometer. On the gyroscope there is no such range: ASR stays at about 5% or less even at $k = 10$.
- *CNN and GRU:* $k approx 3$ to $10$ on both sensors, as long as the signal is not limited to the sensor range (see below).

At equal $k$, the accelerometer remains the weaker point for the tabular models (at $k = 1$, 68% ASR against 30% for the RBF SVM). For the GRU it is the gyroscope at larger scales (at $k = 10$, 32% against 18%).

The sign of $beta$ matters mostly at large scales. On lying windows with noise on the accelerometer X axis, the ASR of the CNN at positive $beta$ exceeds that at negative $beta$ by 1 point at $k = 0.1$, 10 points at $k = 1$ and 30 points at $k = 10$ (averaged over $alpha < 2$).

=== Limiting the signal to the sensor range

So far the noise was unlimited, which shows the full effect of the $alpha$-stable tails. A real sensor, however, cannot record arbitrarily large values. We therefore repeated the single-axis experiments with the perturbed signal limited to the sensor range, first at $gamma = 1$ (@tab:sensor-limit) and then for the whole scale sweep.

#sensor-limit-table

The effect is largest for the CNN: at $alpha = 0.5$, its ASR drops from 59% to 8% on the accelerometer and from 45% to 18% on the gyroscope. Most of its vulnerability to heavy tails thus comes from values that a real sensor could not record. The other models lose up to 13 points, and the RBF SVM almost nothing.

Limiting the features instead shows how much of the damage comes from feature values outside the training range. For the linear SVM, logistic regression and the feature MLP this is a large part on the gyroscope (24 to 39 points) but a small one on the accelerometer (1 to 4 points). The RBF SVM collapses in either case.

@fig:sweep-limit-acc[Figures] @fig:sweep-limit-gyro[and] show the scale sweep with the limited signal, using the same burst positions and random numbers as the unlimited sweep.

#sweep-limit-acc-figure

#sweep-limit-gyro-figure

For the tabular models, most of the effect of $alpha$ remains. At $k = 0.3$ on the accelerometer, going from $alpha = 2$ to $alpha = 0.5$ still adds 63 points for the RBF SVM (67 without the limit) and 44 to 50 points for the linear SVM, logistic regression and the feature MLP (56 to 58 without). For the tree-based models it adds 11 to 22 points (19 to 29 without). Heavy tails thus help most when the noise is small, even if the sensor saturates.

The neural networks change the most. On the accelerometer, the ASR at $k = 10$ drops from 51% to 9% for the CNN and from 18% to 9% for the GRU. The gyroscope then becomes the weaker sensor for both, with 22% for the CNN (38% without the limit) and 29% for the GRU (32% without).

The effect of the sign of $beta$ also shrinks. On lying windows with noise on the accelerometer X axis at $k = 3$, the gap between positive and negative $beta$ falls from 27 to 4 points for the CNN, from 25 to 7 for the GRU, and from 22 to 11 for the random forest. For XGBoost it stays at 23.

== Conclusion

These results are preliminary. The noise scale largely decides which conclusions can be drawn: at $gamma = 1$ several models were already at their ceiling, which hid a strong effect of $alpha$. Comparisons between models or sensors should therefore be made over a range of scales.

The main sources of uncertainty are the 9 test subjects and the 3 training seeds, which matter especially for the GRU. The scale sweeps use only 3 repetitions and single axes.

Whether the noise is limited to the sensor range matters most for the neural networks: without the limit, much of their vulnerability comes from values that a real sensor could not record. For the tabular models, the strong effect of $alpha$ at small scales holds in both cases.

== Appendix: results per axis

#asr-axis-table

#beta-axis-figure
