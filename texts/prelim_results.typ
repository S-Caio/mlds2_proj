#import "dataset_tables.typ": split-table, classes-table
#import "experiment_tables.typ": perturbation-table, hyperparam-table
#import "scale_tables.typ": clean-scale-table, noise-scale-table, asr-sensor-table, burst-figure, asr-sensor-figure
#import "asr_table.typ": asr-table
#import "param_figures.typ": alpha-sensor-figure, beta-sensor-figure, beta-model-figure, axes-model-figure, alpha-trees-figure, alpha-acc-figure, beta-trees-figure, beta-acc-figure, beta-symmetry-figure



== Preliminary Results
=== _Blind perturbations to UCI smartphone recognition dataset_

=== Dataset

UCI smartphone activity dataset: 30 volunteers, aged 19-48, recorded doing certain activities, such as walking, sitting, standing, etc. The sensors present come from a Samsung Galaxy S II smartphone. The main objective is to use accelerometer and gyroscope data (3 axes each) to classify the activity. As volunteers perform a variety of actions during a recording session, the data is divided into "windows," which are each 2.56s long, giving us 128 samples. Windows share a 50% overlap.

In total, there are 10,929 windows, which amounts to an average of 364 per subject, though with a range of [295, 434]. The official, author-given split is:

#split-table

The classes for classification can be seen in @tab:classes. 

#classes-table

== Model Training

We trained a variety of different models in order to abstract away from any model-specific particularities. There were neural network architectures, which were trained on the raw sequence data, and also tabular models which used features created by our own processing pipeline. The pipeline was modeled after the features created by the authors of the dataset, and the resemblance is quite good, so we consider it to be a faithful replication.

We trained on what the authors themselves partitioned as training data and we now report the performance on _unperturbed_ test data in @tab:clean-test. Hyperparameters were picked using a validation set, but we have results from a cross-validation approach as well, available upon request. It is not present here in the name of brevity and because it also uses test subjects during evaluation.

#include "clean_test_table.typ"

Interestingly, most classical ML models performed better than the neural networks. This could be due to the relatively low number of observations and the richness of the feature table the authors put together. 

== Perturbations

Following training, we proceeded to perturb the raw data of the test set with $alpha$-stable noise. We were interested in behaviour along two of the four parameters: tail heaviness $alpha$ and skewness $beta$. The other two parameters, scale $gamma$ and location $mu$ were held fixed at 1 and 0, respectively. $alpha$ decreased from 2 to 0.5 in steps of 0.25, while $beta in {-1, -0.8, -0.6, 0.6, 0.8, 1}$. 

Another feature of our exploration is that we included an option to perturb not only one axis of a sensor, but also combinations. For example, we can perturb only the X-axis of the accelerometer, or X and Y, or X and Z. For now, the perturbations were confined to pairs within the same instrument. This could be modified to include all three axes of any sensor, or attacks _across_ sensors.

The full setting of the experiment can be seen in @tab:perturbation.

#perturbation-table

A summary of the results can be inspected in @tab:asr, where we average over all configurations and focus on the windows of data which were attacked ("hit windows"). To quantify uncertainty, we repeated the whole experiment 10 times, each time drawing new burst positions and new noise values. The confidence intervals reflect this source of randomness only, not the choice of test subjects or the training seed.

#asr-table

It is evident in @tab:asr that neural models trained on raw data, albeit worse in the initial clean test set, seem to be more robust to perturbations on average than any of the tabular models, although the margin over tree-based models is small. The handcrafted features, perhaps due to perturbations of large magnitudes, can't seem to compensate when facing the perturbations. Interestingly, an MLP trained on tabular features suffered just as much from the perturbations as the SVMs and logistic regression, suggesting that the features are a big part of the problem.

In fact, tree-based models seemed to be surprisingly robust to perturbations. Although not quite as resistant as sequence models like CNNs and GRUs, they were much less susceptible to perturbations than SVMs, logistic models, or even the MLP trained on tabular features. 

For a more detailed analysis of the models to each of the $alpha$ and $beta$ parameters, we produced @fig:axes-model[Figures] @fig:beta-model[and]. Since ASR is the percentage of hit windows where the models were fooled, we can treat it as a function $"ASR"(alpha, beta)$. Each line fixes one parameter and varies the other.


As expected, the $alpha$ parameter was a big determinant of attack success. Across models and sensors, a decrease in $alpha$ (heavier tails) led to more misclassified attacks. If we inspect @fig:axes-model closely, we see that at almost any $alpha$, ASR is already high for the tabular models when the accelerometer is attacked. Gyroscope measurements still produce errors, but at much lower rates when $alpha$ is tame. Only when $alpha$ reaches extreme values, such as 0.5, do gyroscope perturbations come close to causing as much damage as accelerometer ones, and only for the SVMs, logistic regression, the feature MLP, and the CNN. The GRU is the exception, as it is more vulnerable to gyroscope attacks at every $alpha$. Of note is also the robustness of tree-based models to gyroscope-based measurements. Unlike in other models, adding noise to gyroscopes seemed to have almost no effect on performance.

#axes-model-figure

@fig:alpha-trees zooms in on the tree-based models, whose curves are hard to read on the full axis. When the accelerometer is attacked, $alpha$ matters for them too: at $beta = 1$, going from $alpha = 2$ to $alpha = 0.5$ raises ASR from 43% to 61% for the random forest and from 33% to 52% for XGBoost. With gyroscope attacks the trend is the same but very small, with ASR rising from 4.5% to about 6% and from 5.5% to 7.4%, respectively.

#alpha-trees-figure

@fig:alpha-acc zooms in on the four models most affected by accelerometer attacks. Their ASR is already high with Gaussian noise, but it still grows as the tails get heavier. Averaged over $beta$, going from $alpha = 2$ to $alpha = 0.5$ raises ASR from 72% to 85% for the linear SVM, from 78% to 84% for the feature MLP, and from 79% to 85% for logistic regression. The RBF SVM starts the highest, at 85%, and gains only about 1 percentage point.

#alpha-acc-figure

Similar to the behaviour documented for $alpha$, more extreme $beta$ values --- that is, more skewness --- also contributed to larger degradations in performance, though $alpha$ seems to be the most relevant parameter. Going from $|beta| = 0.6$ to $|beta| = 1$ raises ASR by at most 5 percentage points when averaged over $alpha < 2$, but the rise reaches about 11 points for the CNN at $alpha = 0.5$ when the gyroscope is attacked. There seems to be a small asymmetry in the effect of $beta$, with $beta > 0$ having a slightly larger effect on random forests, XGBoost, and the CNN when the accelerometer is attacked (4 to 6 percentage points, again averaged over $alpha < 2$). For GRUs the direction depends on the sensor: $beta > 0$ is more harmful on the accelerometer, but $beta < 0$ is on the gyroscope. These differences had the same sign in all 10 repetitions. The effect doesn't seem clear for any of the other tabular models.


#beta-model-figure

The effect of $beta$ on the tree-based models is easier to see in @fig:beta-trees. For accelerometer attacks at $alpha = 0.5$, the random forest reaches 61% ASR at $beta = 1$ but only 52% at $beta = -1$; for XGBoost the values are 52% and 46%. For gyroscope attacks the two sides are nearly identical.

#beta-trees-figure

@fig:beta-acc does the same for the four models most affected by accelerometer attacks. Here the curves are close to symmetric in $beta$. The RBF SVM barely reacts to either parameter, staying between 85% and 87% ASR throughout, while the linear SVM depends the most on $alpha$, going from 72% with Gaussian noise to 84--85% at $alpha = 0.5$.

#beta-acc-figure

To check the symmetry in $beta$ directly, @fig:beta-symmetry shows the ASR at $+|beta|$ minus the ASR at $-|beta|$. For the RBF SVM, logistic regression, and the feature MLP the difference stays within 1 percentage point of zero for both sensors, so the sign of $beta$ makes practically no difference. The linear SVM deviates slightly, by less than 2 points. The other four models are clearly asymmetric when the accelerometer is attacked: positive $beta$ is more harmful at every $alpha < 2$, by up to 11 points for the CNN, 9 to 10 for the random forest, and 6 to 7 for XGBoost and the GRU. On the gyroscope, the tree-based models are symmetric, while the CNN and especially the GRU are more vulnerable to negative $beta$, by up to 4 and 10 points, respectively. The gap generally widens with $|beta|$ and with heavier tails, although on the accelerometer it stops growing, or shrinks, at the smallest $alpha$ values.

#beta-symmetry-figure

Perhaps the most striking finding is that models reliant on tabular features saw dramatic decreases in performance (85% ASR for RBF SVM when the accelerometer is attacked) even with Gaussian noise. This pattern is present especially when the accelerometer was attacked, as opposed to the gyroscope. Initially, this was puzzling, so we wanted to dig into the phenomenon a little. We suspect that the main culprit is the scale ($gamma$) parameter, though we have not yet tested other values. Throughout all of our tests we kept it at 1, and we never set the scale to be in a reasonable range for what the sensors capture. This is displayed in @tab:noise-scale and @fig:burst, where we see the magnitude of the sampled noise and plot how many of these observations were beyond the sensor range. Even with Gaussian noise, setting $gamma = 1$ and foregoing clipping means that a whopping 24% of perturbed accelerometer samples are taken to a space that where observed recordings saturate. At a Cauchy-like distribution, where $alpha = 1$, the same figure is almost 40%. For the gyroscope, the figures were much more realistic, which is why the models see lower success rate there.

#noise-scale-table

#burst-figure

The scale of the noise is thus clearly something of crucial importance. While understanding how $alpha$-stable noise impacts classification is the objective of the study, maintaining some reasonable bounds for the attacks also seems like a prudent thing to do. Otherwise, comparisons between attacks on different sensors risk being unfair, leading to wrong conclusions.

== Conclusion

These are still preliminary results. Repeating the perturbations 10 times showed that the results depend little on where the bursts land. The remaining uncertainty comes from the models and the data: we have only 3 training seeds, which matters especially for the GRU, and 9 test subjects. However, special attention should be drawn at this early stage to the scale parameter and how it generates data which is impossibly large for the parameters. We can either set the standard deviation of the noises based on training data, or perhaps normalise the raw data, perturb in this normalised space, and then transform back to the original units.





