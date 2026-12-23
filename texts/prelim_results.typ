#import "dataset_tables.typ": split-table, classes-table
#import "experiment_tables.typ": perturbation-table, hyperparam-table
#import "scale_tables.typ": clean-scale-table, noise-scale-table, asr-sensor-table, burst-figure, asr-sensor-figure
#import "asr_table.typ": asr-table
#import "param_figures.typ": alpha-sensor-figure, beta-sensor-figure, beta-model-figure, axes-model-figure, alpha-trees-figure, alpha-acc-figure, beta-trees-figure, beta-acc-figure, beta-symmetry-figure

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

We then perturbed the raw test data with $alpha$-stable noise, varying tail heaviness $alpha$ (from 2 to 0.5 in steps of 0.25) and skewness $beta in {-1, -0.8, -0.6, 0, 0.6, 0.8, 1}$. Scale $gamma$ and location $mu$ were fixed at 1 and 0. The case $beta = 0$ (symmetric noise) was added afterwards with the same burst positions and random numbers; averages over $beta$, such as those in @tab:asr, use only the six non-zero values.

We perturbed either a single axis or a pair of axes of the same sensor. This could be extended to all three axes, or to attacks _across_ sensors. @tab:perturbation gives the full setup.

#perturbation-table

@tab:asr summarises the results on the attacked windows ("hit windows"). We repeated the experiment 10 times with new burst positions and noise values. The confidence intervals reflect only this source of randomness, not the choice of test subjects or training seed.

#asr-table

Although worse on clean data, the neural models trained on raw data were on average more robust than any tabular model. The MLP trained on tabular features suffered as much as the SVMs and logistic regression, suggesting that the features are a big part of the problem. The tree-based models are the exception: they use the same features, but were only slightly less robust than the CNN and GRU.

@fig:axes-model[Figures] @fig:beta-model[and] show the attack success rate (ASR) as a function of $alpha$ and $beta$; each line fixes one parameter and varies the other.

As expected, heavier tails (smaller $alpha$) led to more errors across models and sensors. When the accelerometer is attacked, ASR is already high for the tabular models at almost any $alpha$. Gyroscope attacks do much less damage at moderate $alpha$. They approach the accelerometer only at extreme values such as 0.5, and only for the SVMs, logistic regression, the feature MLP, and the CNN. The GRU is the exception, being more vulnerable to gyroscope attacks at every $alpha$, while the tree-based models are barely affected by them.

#axes-model-figure

@fig:alpha-trees zooms in on the tree-based models. For accelerometer attacks at $beta = 1$, going from $alpha = 2$ to $alpha = 0.5$ raises ASR from 43% to 61% for the random forest and from 33% to 52% for XGBoost. For gyroscope attacks it rises only from 4.5% to about 6% and from 5.5% to 7.4%, respectively.

#alpha-trees-figure

@fig:alpha-acc zooms in on the four models most affected by accelerometer attacks. Averaged over $beta$, the same change in $alpha$ raises ASR from 72% to 85% for the linear SVM, from 78% to 84% for the feature MLP, and from 79% to 85% for logistic regression. The RBF SVM starts at 85% and gains only about 1 percentage point.

#alpha-acc-figure

More skewness (larger $|beta|$) also increased ASR, but less than $alpha$ did. Going from $|beta| = 0.6$ to $|beta| = 1$ adds at most 5 percentage points when averaged over $alpha < 2$, and about 11 points in the most extreme case (the CNN at $alpha = 0.5$ under gyroscope attack).

#beta-model-figure

@fig:beta-trees zooms in on the tree-based models. For accelerometer attacks at $alpha = 0.5$, the random forest reaches 61% ASR at $beta = 1$ but only 52% at $beta = -1$; for XGBoost the values are 52% and 46%. For gyroscope attacks the two sides are nearly identical.

#beta-trees-figure

For the four models most affected by accelerometer attacks (@fig:beta-acc), the curves are close to symmetric in $beta$.

#beta-acc-figure

@fig:beta-symmetry checks this symmetry directly, as the ASR at $+|beta|$ minus the ASR at $-|beta|$. The sign of $beta$ makes practically no difference for the RBF SVM, logistic regression, and the feature MLP (within 1 percentage point), and little for the linear SVM (under 2 points). For the other four models, positive $beta$ is more harmful on the accelerometer, by up to 11 points for the CNN, 9 to 10 for the random forest, and 6 to 7 for XGBoost and the GRU. On the gyroscope, the tree-based models are symmetric, while negative $beta$ is more harmful for the CNN (up to 4 points) and the GRU (up to 10 points). Averaged over $alpha < 2$, these differences had the same sign in all 10 repetitions.

#beta-symmetry-figure

Perhaps the most striking finding is how badly the tabular models did under accelerometer attacks even with Gaussian noise (85% ASR for the RBF SVM). We suspect the main culprit is the scale $gamma$, which we kept at 1 without matching it to the range of the sensors, though we have not yet tested other values. @tab:noise-scale and @fig:burst show the consequence: even with Gaussian noise, 24% of the perturbed accelerometer samples lie beyond the sensor range, and almost 40% at $alpha = 1$. For the gyroscope the noise was much more realistic, which is why ASR is lower there.

#noise-scale-table

#burst-figure

The scale of the noise is thus crucial. Without reasonable bounds, comparisons between attacks on different sensors risk being unfair and leading to wrong conclusions.

== Conclusion

These results are preliminary. They depend little on where the bursts land; the remaining uncertainty comes from having only 3 training seeds, which matters especially for the GRU, and 9 test subjects. The next step is to fix the noise scale, which currently produces values impossible for the sensors. We could set it from the standard deviation of the training data, or normalise the raw data, perturb it, and transform it back to the original units.
