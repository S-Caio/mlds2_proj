#import "dataset_tables.typ": split-table, classes-table
#import "experiment_tables.typ": perturbation-table, hyperparam-table
#import "scale_tables.typ": clean-scale-table, noise-scale-table, asr-sensor-table, burst-figure, asr-sensor-figure
#import "asr_table.typ": asr-table
#import "param_figures.typ": alpha-sensor-figure, beta-sensor-figure, alpha-model-figure, beta-model-figure, axes-model-figure



== Preliminary Results
=== _Blind perturbations to UCI smartphone recognition dataset_

This is a first step towards documenting and understanding the potential of $alpha$-stable noise in adversarial attacks. In the following, we will go through models used, their initial performance, how the attacks were made, and what the results were. 

=== Dataset

The main dataset for this approach is the UCI smartphone activity dataset. In terms of basic statistics for the dataset, we can report that there were 30 volunteers, aged 19-48, who were recorded doing certain activities, such as walking, sitting, standing, and so on. The sensors present come from a Samsung Galaxy S II smartphone. The main objective is to use accelerometer and gyroscope data (3 axes each) to classify the activity. As volunteers perform a variety of actions during a recording session, the data is divided into "windows," which are each 2.56s long, giving us 128 samples. Windows share a 50% overlap.

In total, there are 10,929 windows, which amounts to an average of 364 per subject, though with a range of [295, 434]. The official, author-given split is:

#split-table

The classes for classification can be seen in @tab:classes. Clearly, postural transitions represented a very small (5%) share of observations, so classifying them is expected to be difficult for models. This will be reflected especially in metrics that balance recall with precision, such as F1.

#classes-table

== Model Training

We trained a variety of different models in order to abstract away from any model-specific particularities. There were neural network architectures, which were trained on the raw sequence data, and also tabular models which used features created by our own processing pipeline. The pipeline was modeled after the features created by the authors of the dataset, and the resemblance is quite good, so we consider it to be a faithful replication.

We trained on what the authors themselves partitioned as training data and we now report the performance on _unperturbed_ test data in @tab:clean-test. Hyperparameters were picked using a validation set, but we have results from a cross-validation approach as well, available upon request. It is not present here in the name of brevity and because it also uses test subjects during evaluation.

#include "clean_test_table.typ"

Interestingly, most classical ML models performed better than the neural networks, irrespective of the metric used. This could be due to the relatively low number of observations and the richness of the feature table the authors put together. We can see that an MLP trained solely on those features has similar performance to the rest of the classical ML models. As possible extensions we could try the new class of tabular foundation models on this data to see how they perform as well.

== Perturbations

Following training, we proceeded to perturb the raw data of the test set with $alpha$-stable noise#footnote("As this is an internal report I won't go into the details of the distribution."). We were interested in behaviour along two of the four parameters: tail heaviness $alpha$ and skewness $beta$. The other two parameters, scale $gamma$ and location $mu$ were held fixed at 1 and 0, respectively. At this early stage we crudely varied $alpha$ and $beta$ around a grid. $alpha$ decreased from 2 to 0.5 in steps of 0.25, while $beta in {-1, -0.8, -0.6, 0.6, 0.8, 1}$. The only exception is when $alpha = 2$, where $beta = 0$ because $beta$ has no effect on the distribution at that $alpha$ value. If we want to explore the space better, we could use Gaussian Processes to find the parameters that generated maximum damage.

Another feature of our exploration is that we included an option to perturb not only one axis of a sensor, but also combinations. For example, we can perturb only the X-axis of the accelerometer, or X and Y, or X and Z. For now, the perturbations were confined to pairs within the same instrument. This could be modified to include all three axes of any sensor, or attacks _across_ sensors.

The full setting of the experiment can be seen in @tab:perturbation.

#perturbation-table

A summary of the results can be inspected in @tab:asr, where we average over all configurations and focus on the windows of data which were attacked ("hit windows"). To quantify uncertainty, we repeated the whole experiment 10 times, each time drawing new burst positions and new noise values. The confidence intervals reflect this source of randomness only, not the choice of test subjects or the training seed.

#asr-table

It is evident in @tab:asr that neural models trained on raw data, albeit worse in the initial clean test set, seem to be more robust to perturbations on average than any of the tabular models, although the margin over tree-based models is small. The handcrafted features, perhaps due to perturbations of large magnitudes, can't seem to compensate when facing the perturbations. Interestingly, an MLP trained on tabular features suffered just as much from the perturbations as the SVMs and logistic regression, suggesting that the features are a big part of the problem.

In fact, tree-based models seemed to be surprisingly robust to perturbations. Although not quite as resistant as sequence models like CNNs and GRUs, they were much less susceptible to perturbations than SVMs, logistic models, or even the MLP trained on tabular features. It remains unclear why such models, trained on the exact same features, performed so much better. 


For a more detailed analysis of the models to each of the $alpha$ and $beta$ parameters, we produced @fig:axes-model[Figures] @fig:beta-model[and]. Since ASR is the percentage of hit windows where the models were fooled, we can treat it as a function $"ASR"(alpha, beta)$. Each line fixes one parameter and varies the other.


As expected, the $alpha$ parameter was a big determinant of attack success. Across models and sensors, a decrease in $alpha$ (heavier tails) led to more misclassified attacks. If we inspect @fig:axes-model closely, we see that at almost any $alpha$, ASR is already high for the tabular models when the accelerometer is attacked. Gyroscope measurements still produce errors, but at much lower rates when $alpha$ is tame. Only when $alpha$ reaches extreme values, such as 0.5, do gyroscope perturbations come close to causing as much damage as accelerometer ones, and only for the SVMs, logistic regression, the feature MLP, and the CNN. The GRU is the exception, as it is more vulnerable to gyroscope attacks at every $alpha$. Of note is also the robustness of tree-based models to gyroscope-based measurements. Unlike in other models, adding noise to gyroscopes seemed to have almost no effect on performance.

#axes-model-figure

Similar to the behaviour documented for $alpha$, more extreme $beta$ values --- that is, more skewness --- also contributed to larger degradations in performance, though $alpha$ seems to be the most relevant parameter. Going from $|beta| = 0.6$ to $|beta| = 1$ raises ASR by at most 5 percentage points when averaged over $alpha < 2$, but the rise reaches about 11 points for the CNN at $alpha = 0.5$ when the gyroscope is attacked. There seems to be a small asymmetry in the effect of $beta$, with $beta > 0$ having a slightly larger effect on random forests, XGBoost, and the CNN when the accelerometer is attacked (4 to 6 percentage points, again averaged over $alpha < 2$). For GRUs the direction depends on the sensor: $beta > 0$ is more harmful on the accelerometer, but $beta < 0$ is on the gyroscope. These differences had the same sign in all 10 repetitions. The effect doesn't seem clear for any of the other tabular models.


#beta-model-figure

Perhaps the most striking finding is that models reliant on tabular features saw dramatic decreases in performance (85% ASR for RBF SVM when the accelerometer is attacked) even with Gaussian noise. This pattern is present especially when the accelerometer was attacked, as opposed to the gyroscope. Initially, this was puzzling, so we wanted to dig into the phenomenon a little. We suspect that the main culprit is the scale ($gamma$) parameter, though we have not yet tested other values. Throughout all of our tests we kept it at 1, and we never set the scale to be in a reasonable range for what the sensors capture. This is displayed in @tab:noise-scale and @fig:burst, where we see the magnitude of the sampled noise and plot how many of these observations were beyond the sensor range. Even with Gaussian noise, setting $gamma = 1$ and foregoing clipping means that a whopping 24% of perturbed accelerometer samples are taken to a space that where observed recordings saturate. At a Cauchy-like distribution, where $alpha = 1$, the same figure is almost 40%. For the gyroscope, the figures were much more realistic, which is why the models see lower success rate there.

#noise-scale-table

#burst-figure

The scale of the noise is thus clearly something of crucial importance. While understanding how $alpha$-stable noise impacts classification is the objective of the study, maintaining some reasonable bounds for the attacks also seems like a prudent thing to do. Otherwise, comparisons between attacks on different sensors risk being unfair, leading to wrong conclusions.

== Conclusion

These are still preliminary results. Repeating the perturbations 10 times showed that the results depend little on where the bursts land. The remaining uncertainty comes from the models and the data: we have only 3 training seeds, which matters especially for the GRU, and 9 test subjects. However, special attention should be drawn at this early stage to the scale parameter and how it generates data which is impossibly large for the parameters. We can either set the standard deviation of the noises based on training data, or perhaps normalise the raw data, perturb in this normalised space, and then transform back to the original units.





