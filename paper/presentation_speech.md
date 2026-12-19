# Presentation Speech: AM01, AE vs AAE on the KUKA dataset

20 content slides, 4 speakers, 5 slides each, about 1 minute per slide (20 minutes in total).
The title slide and the final "Thank you" slide are not counted.

For every slide there are two parts:

- **Say**: what to say during the talk (about one minute, 120 to 150 words).
- **Deeper notes and likely questions**: extra detail and reasons, to answer the professors' questions on that slide. All numbers come from the paper (`paper/MLinAPP_report_template.tex`), the notebooks, `config/params_validated.yaml` and `reports/tables/`.

## Speaker split

| Part | Slides | Topic | Speaker |
| --- | --- | --- | --- |
| 1 | 1-5 | Introduction, EDA, preprocessing | Speaker 1 |
| 2 | 6-10 | Autoencoder (AE) | Speaker 2 |
| 3 | 11-15 | Adversarial autoencoder (AAE) | Speaker 3 |
| 4 | 16-20 | Results | Speaker 4 |

Handover lines (one sentence at the end of each part):

- 1 to 2: "Now that the data is ready, [name] will show the model we use as the baseline."
- 2 to 3: "The AAE keeps all of this unchanged. [name] will show the only thing we add."
- 3 to 4: "Finally, [name] will show whether this addition actually helps, and where."

---

## Part 1: Introduction, EDA and preprocessing (Speaker 1)

### Title slide (about 10 seconds)

**Say.** Good morning. We are Francesco D'Angelo, Adamo Nardelli, Miriana Sette and Michelangelo Ungolo, and we present project AM01: detecting anomalous behaviour in an industrial robot. In particular we compare a convolutional autoencoder with an adversarial autoencoder.

### Slide 1: The problem and our question

**Say.**
Our data comes from a KUKA industrial robot that records 85 electrical and inertial channels. We have two recordings: about 234 thousand samples of normal movement, and about 41 thousand samples in which the robot executes the same program more slowly. A slower execution can mean a configuration error or mechanical wear, but it is subtle: the values stay in a plausible range, and only their combination and timing change. Labels are also rare, so we learn the normal behaviour and flag deviations from it. We train only on normal windows, and we use the labelled data only for validation and testing.

Our question is simple: does an adversarial component improve a reconstruction-based detector when every other choice is kept identical? On the right you see what the two models share: the split, the preprocessing, the encoder and decoder, the window, the score and the threshold rule. The only difference is a discriminator, used only during training.

**Deeper notes and likely questions.**
- *Why "semi-supervised" and not unsupervised?* Training uses only normal data and no labels. The labelled validation set (normal and slow windows) is used to select hyperparameters and to calibrate the threshold. This is the standard semi-supervised setting for anomaly detection.
- *Why such a strict comparison?* A different window length, network size, score or threshold could explain the whole difference between two models. Keeping everything identical lets us attribute the gain to the adversarial term. This is the main design principle of the project.
- *Why not a supervised classifier?* In practice the anomalies are rare and costly to label, and we would only learn this specific kind of slowdown. A model of normal behaviour can, in principle, flag any deviation.
- *Window size and latent size are the same?* Yes: W = 64 and latent map 32 x 16 for both. The 160,277 parameters of the encoder and decoder are identical. The discriminator (53,473 parameters) exists only in training.

### Slide 2: Exploratory analysis: decisions

**Say.**
Three EDA findings shaped the pipeline. First, the action column. It is the index of the program step being executed, from 0 to 31. It is not a physical measurement, and as a predictor of the label it is almost random, with a ROC-AUC of about 0.54. We removed it, because otherwise the autoencoder would spend capacity learning to reconstruct a command label instead of the physical signals. We still used it for analysis: the median duration of a step is 100 samples in the normal recording, 120 in the first part of the slow one and 160 after about sample 22,500. So the slowdown is mild at first and stronger later.

Second, the Spearman correlation: the electrical quantities are almost perfectly correlated, and 66 of the 85 channels have a correlation above 0.5 with another channel. Normal behaviour is joint, so the model must see all channels together. Third, the lag-1 autocorrelation is above 0.99: the row order is the time order, and this rules out random splits.

**Deeper notes and likely questions.**
- *How do you know the slow file has a label column?* The slow file has 87 columns: action, 85 channels and a column called `anomaly` that is always 1. It was removed (it would be a perfect leak).
- *Why Spearman and not Pearson?* Spearman measures monotonic relationships and is robust to the heavy-tailed, non-Gaussian distributions of the inertial channels. The numbers: |rho| > 0.99 among electrical quantities, up to 0.96 within the same IMU and 0.89 between different IMUs.
- *Could action help as an input (for example as an embedding)?* It might help to condition the reconstruction on the program step, but then part of the anomaly (the longer step duration) would be "explained" by the input. Our goal was to model the physical signals only. Its ROC-AUC of 0.54 as a predictor shows it is not discriminative on its own.
- *How did you find the two regimes of the slow recording?* From the action segment durations (100 / 120 / 160 samples) and from a motion-energy analysis per quarter of the slow recording: the energy ratio to normal is about 0.75 in the first two quarters and about 0.56 to 0.59 in the last two. A simple duration indicator separates the second half much better (ROC-AUC 0.94) than the first half (0.88).
- *Sampling frequency?* There are no timestamps, so we cannot know it. Everything is measured in samples.

### Slide 3: Preprocessing (1/3): feature selection

**Say.**
Feature selection in our case means two things: removing what is not a physical signal, and deliberately not reducing the rest. We dropped action and the anomaly label column, and kept all 85 channels: 8 electrical quantities and, for each of the 7 inertial sensors, three accelerations, three angular velocities, an orientation quaternion and a temperature. We did not select a subset, because the channels are strongly correlated and the normal behaviour lives in these correlations: every filter of the first convolutional layer combines all 85 channels. We did not apply PCA either: 32 components are needed to explain 90% of the variance, and no single component separates normal from slow. The temperature channels that are constant were kept: after scaling they are constant, the model reconstructs them perfectly and they add zero error. Finally, no sensor reaches its hardware limits, so no saturation handling was needed.

**Deeper notes and likely questions.**
- *Why keep constant channels? They are useless.* They are harmless: after min-max scaling they are a constant value, the network reproduces them exactly, and their contribution to the MSE is zero. Removing them would change the input dimension without any benefit, and keeping 85 channels keeps the pipeline uniform. (EDA found 4 channels with zero variance in the raw normal data; after scaling on the training rows 6 temperature channels are constant.)
- *Why not PCA as a preprocessing step?* PCA is linear and the variance is spread over many components (10 components explain only 54%; 32 for 90%, 56 for 99%). The single components do not separate the classes: PC1 has ROC-AUC 0.52 on a random sample of normal data. The apparent separation on the first block was an artefact of the contiguous initial block. The convolutional autoencoder already learns a non-linear compression.
- *Saturation check?* Gyroscopes saturate at +-2000 and accelerometers at +-16. The percentage of saturated raw values is 0%.
- *Why not drop highly correlated channels?* Redundant channels give the model a consistency check: a slowdown changes how channels move together. Dropping them would remove exactly this information.

### Slide 4: Preprocessing (2/3): scaling and clipping

**Say.**
The channels have very different ranges: accelerations reach about plus or minus 15, angular velocities about plus or minus 2000. Since our score is a squared error averaged over channels, without scaling the largest channels would dominate it. So we rescale each channel to the interval from minus 1 to 1 with a min-max scaler. Importantly, the scaler is fitted only on the samples of the training chunks, about 160 thousand rows, and then applied unchanged to validation and test of both recordings, so there is no leakage. Because the normal recording drifts over time, some unseen values fall slightly outside the training range: less than 0.05% of the values, on at most 28 channels. We clip them to minus 1 and 1. This is exactly the output range of the tanh at the end of the decoder, so every target is reachable.

**Deeper notes and likely questions.**
- *Why min-max and not standardisation (z-score)?* The decoder ends with tanh, whose output is in (-1, 1). Min-max to [-1, 1] matches this range exactly. With a z-score, targets would be unbounded and partly unreachable by tanh.
- *Doesn't clipping hide anomalies?* The amount is tiny: before clipping 0.0010% of the normal values and 0.0289% of the slow values were out of range. The slow anomaly is a change in timing and combination, not in range, so clipping does not remove the signal. Without clipping, a single unreachable value could produce an error the model can never reduce, on normal data as well.
- *Why fit on training only?* Fitting on all data would leak information about the validation and test distribution (including the slow data) into the preprocessing. The scaler is saved in `data/processed/scaler.pkl` with a checksum in the manifest.
- *Why does the normal recording drift?* Some channels (for example the quaternions of IMU 3, and temperatures) vary slowly over the recording. EDA classified channels by block drift versus noise. This is also a reason for the interleaved split (next slide).

### Slide 5: Preprocessing (3/3): interleaved partitioning (animated, 10 clicks)

**Say.** *(click through while speaking)*
This is the most important preprocessing step. *(click 1)* Both recordings are cut into consecutive chunks of 1024 samples. *(clicks 2 to 6)* Whole chunks are then dealt to the partitions: for the normal recording 70% to training, 15% to validation and 15% to test; for the slow recording half to validation and half to test. They are dealt in turn, so every partition is spread over the whole recording. *(click 7)* Where two consecutive chunks belong to different partitions we leave a guard band of W samples empty, so no window of one partition can overlap a window of another. This is checked automatically after every split. *(click 8)* Inside each chunk we cut windows on the fly: stride W over 4 for training, *(click 9)* and W over 2 for validation and test, so every evaluation window is scored once. *(click 10)* Why not a random split? Adjacent samples are almost identical, so a random split puts near-copies in train and test. Why not a chronological cut? Both recordings change over time, so validation and test would see different behaviours.

**Deeper notes and likely questions.**
- *How exactly are chunks assigned?* The rule is implemented in `assign_chunks_spread` (`src/data/partitioning.py`). In the animation each new chunk goes to the partition that is furthest behind its quota, which reproduces the pattern of the partition figure in notebook 02 (the slow recording alternates validation / test). The normal recording has 229 chunks, the slow one 41. (Check the source before the exam if you want to quote the exact rule.)
- *Why chunks of 1024?* Much longer than the window (W = 64), so most windows are inside a chunk and the guard bands waste little data; and short enough to have many chunks, so each partition samples the whole recording.
- *Why is the guard band exactly W samples?* A window of W samples starting in one chunk can extend at most W - 1 samples beyond it. With W empty samples between two partitions, no window can contain samples of two different partitions. `verify_no_leakage` checks disjointness and the minimum gap.
- *Why is the drift a problem for a chronological cut?* The normal recording drifts, and the slow recording becomes slower in its second part. A chronological 50/50 cut of the slow data would put the mild part in validation and the strong part in test (or the opposite): the threshold would be calibrated on a different kind of anomaly.
- *Why stride W/4 in training?* More (overlapping) training windows, a form of data augmentation by shifting: 9324 training windows. For evaluation, stride W/2 avoids counting nearly the same window many times.
- *Window counts (W = 64):* train 9324 (normal only), validation 982 normal and 590 slow, test 952 normal and 560 slow. The slow fraction in test is 0.37.
- *Kim et al. and point adjustment?* We evaluate each window once and do not use point adjustment, which is known to inflate time-series anomaly detection scores.

---

## Part 2: Autoencoder (Speaker 2)

### Slide 6: AE (1/2): a fully convolutional 1D autoencoder

**Say.**
Our baseline is a fully convolutional one-dimensional autoencoder, with no dense layers. It treats the 85 channels as input feature maps and convolves along time. A window of 85 channels by 64 time steps goes through three convolutional layers with 128, 64 and 32 filters and kernel sizes 5, 3 and 3, each followed by ReLU. The first two are followed by max pooling of size 2, so the length goes from 64 to 16. A final 1 by 1 convolution projects to 32 latent channels, so the code is a 32 by 16 map that still has a time axis. The decoder mirrors the encoder: two transposed convolutions with kernel 4 and stride 2 bring the length back to 64, and a final convolution to 85 channels is followed by tanh. As the formula shows, every filter mixes all 85 channels over a short time interval, and the same filter is applied at every position. In total the network has about 160 thousand parameters.

**Deeper notes and likely questions.**
- *Why convolutional and not a dense autoencoder on a flattened window?* A dense layer has no weight sharing along time; a convolution learns local temporal patterns that are valid at any position, with far fewer parameters and translation equivariance in time.
- *Why not an LSTM?* We wanted a strong but simple baseline that trains fast and that can be shared exactly with the AAE. Recurrent / forecasting models are listed as future work in the paper.
- *Compression ratio?* Input 85 x 64 = 5440 values; code 32 x 16 = 512 values, about 10.6 times smaller.
- *Why keep a time axis in the latent?* A fully convolutional code keeps the temporal structure, which matters for a slowdown (timing). A dense bottleneck would have to encode timing in an unstructured vector.
- *Why tanh at the output?* The data are scaled to [-1, 1], tanh has the same range.
- *Why transposed convolutions with kernel 4 and stride 2?* Each one exactly doubles the length (16 to 32 to 64), mirroring the two poolings.

### Slide 7: AE (2/2): from reconstruction to anomaly score

**Say.**
The same function plays two roles. The per-window error is the mean squared error over all channels and time steps. During training we minimise its average over batches of normal windows, so the network learns to rebuild normal behaviour. At inference the weights are frozen, and the error of each window becomes its anomaly score: no labels are involved. A window that the model cannot rebuild is unlike the normal data it was trained on. A threshold tau then turns the score into a decision. The key design trade-off is the size of the bottleneck. If the code is too small, the model cannot represent the normal variability and normal windows get high errors. If it is too large, the network approaches the identity and reconstructs anomalies too, so they get low errors. This is why the window length, the latent size and the width are not fixed by hand but selected on validation.

**Deeper notes and likely questions.**
- *Why MSE and not MAE or a per-channel max?* MSE is the training loss, so the score is consistent with what the model optimises. It was fixed for both models: changing it for one model would break the controlled comparison. A per-channel score could be more sensitive but is not part of this study.
- *Does averaging over 85 channels and 64 steps dilute the anomaly?* Yes, partly. The paper says it in the discussion: on the mildly slowed windows the averaged error leaves little margin. This is a known limitation.
- *Why would an anomaly be reconstructed badly?* The decoder only learned to produce normal-looking signals. A slow window has a different timing, so the decoder produces a normal trajectory that does not match it (see the reconstruction slide).
- *Is the training objective a likelihood?* Under a Gaussian noise model with fixed variance, minimising MSE corresponds to maximising likelihood, but we use it as a plain reconstruction loss.

### Slide 8: AE: validation protocol

**Say.**
All hyperparameters were chosen on the validation set, which contains 982 normal and 590 slow windows. Every configuration was trained with three seeds, 7, 42 and 123, with up to 300 epochs, and we selected the configuration with the highest mean validation PR-AUC. Ties are broken by lower standard deviation and then higher ROC-AUC. We use two metrics. ROC-AUC is the probability that a slow window scores above a normal one, and it does not depend on the class ratio. PR-AUC, computed as average precision, is dominated by the highest scores, so it penalises normal windows that look anomalous: this is why we use it for selection. The decision threshold is the one that maximises F1 on validation, and it is applied unchanged to the test set. Selection happens in two stages: first the shared architecture on the AE, then only the adversarial hyperparameters on the AAE. The test set is used once, at the end.

**Deeper notes and likely questions.**
- *Isn't using labelled anomalies in validation "cheating" for an unsupervised method?* The setting is semi-supervised: the model never trains on anomalies. Labels are used only to compare configurations and to set one scalar threshold, as is common practice. Both models use the same labelled validation data in the same way.
- *Why PR-AUC for selection rather than ROC-AUC?* PR-AUC depends on the precision of the first alarms and penalises normal windows with high scores (false alarms), which matter in practice. Its random baseline equals the anomaly fraction (0.37 on test).
- *Why three seeds?* Training is stochastic; a single seed could select a lucky configuration. Mean over seeds, with std as a tie-breaker, prefers configurations that are good and stable.
- *Why max-F1 for the threshold?* It balances precision and recall without fixing either in advance. Each trained model (each seed) gets its own threshold, calibrated on validation.
- *Early stopping uses labels?* No: it uses only the reconstruction loss on normal validation windows (next slides).

### Slide 9: AE: validated hyperparameters

**Say.**
For the AE we searched the shared architecture: window length 32 or 64, latent channels 8, 16 or 32, and three encoder widths. That is 18 configurations, each with three seeds, so 54 runs. The plot shows the mean validation PR-AUC. The clearest effect is the width: the widest encoder, 128-64-32, is the best for every combination of window and latent size, by 0.04 to 0.13. The effect of W and L is smaller and not monotonic. The selected configuration is W equal to 64, 32 latent channels and filters 128-64-32, with a validation PR-AUC of 0.902 plus or minus 0.048. These three values are then frozen: the AAE inherits them, so the two models have exactly the same architecture.

**Deeper notes and likely questions.**
- *Why W = 64 and not longer, given that action steps last about 100 to 160 samples?* EDA suggested the step duration as an upper scale. On validation, 64 was better than 32 with the widest encoder and L = 32. A window shorter than a step still captures the local pace. (The paper's hyperparameter table also lists 128 in the search space; the validation log in `reports/tables/validation_results_ae.csv` contains W = 32 and 64.)
- *Non-monotonic L: why?* The capacity trade-off: a bigger latent can make the model closer to the identity. With W = 32 the best L was 16; with W = 64 it was 32. Differences in W and L are within about one standard deviation.
- *Isn't the widest network just the biggest? Why not try even wider?* Width gave the largest gain; a bigger grid was limited by compute (each run is about 2 minutes on the cluster, 54 runs in total). It is a possible extension.
- *Std 0.048 is large.* Yes, the AE is quite seed-sensitive; this is visible again on test (std 0.047 in ROC-AUC). The AAE turned out to be more stable.

### Slide 10: AE: training methodology

**Say.**
The training recipe is fixed and is shared by the AAE generator. We use Adam with learning rate 10 to the minus 3, weight decay 10 to the minus 4, gradient clipping at norm 1, batch size 256 and at most 300 epochs, on the 9324 normal training windows. Against overfitting we monitor the reconstruction loss on the normal validation windows. If it does not improve by at least 10 to the minus 5 for 25 epochs, we stop and restore the best epoch. No anomaly label is used to stop. In practice, in most final runs the loss was still slowly improving, so the budget of 300 epochs was reached and the criterion mainly selected the best checkpoint. The final model was trained with five seeds, 42, 123, 7, 5 and 17, to measure not only the mean result but also its variability.

**Deeper notes and likely questions.**
- *Why weight decay and gradient clipping?* Two standard regularisers: weight decay limits the weight norm, clipping keeps updates bounded and avoids occasional large steps.
- *Why early stopping on normal data only?* Using slow windows to stop would leak label information into training. Monitoring the normal reconstruction loss is label-free and measures generalisation on unseen normal data.
- *Best epochs?* AE: mean best epoch about 277 (seed 7 stopped early at epoch 232, best at 207). Training time is about 107 seconds per run on the cluster GPU.
- *Why different seeds for the final training than for validation?* The final seeds include the validation seeds plus two new ones (5, 17), to check that the result is not tied to the seeds used for selection.
- *Optimiser betas?* The config sets beta1 = 0.5 and beta2 = 0.999 in the training section (the paper states beta = (0.5, 0.999) explicitly for the discriminator).

---

## Part 3: Adversarial autoencoder (Speaker 3)

### Slide 11: AAE (1/2): a discriminator on the reconstructions

**Say.**
The adversarial autoencoder uses exactly the same encoder and decoder, so the same 160 thousand parameters. What we add is a discriminator that works in the data space. It receives a window and outputs an unbounded score, and it is trained to tell real normal windows from their reconstructions. The autoencoder as a whole plays the role of the generator. The discriminator has three convolutional blocks with 32, 64 and 128 filters, kernel 4 and stride 2, LeakyReLU, batch normalisation from the second block and a linear output, all with spectral normalisation: about 53 thousand parameters. It is used only during training: at test time, the score is the same window MSE as for the AE. Why the data space and not the latent space, as in the original AAE? A latent critic only makes the codes follow a prior. A critic on the reconstructions acts directly on the signals from which the score is computed.

**Deeper notes and likely questions.**
- *Is this really an "adversarial autoencoder"?* The original AAE by Makhzani et al. puts the discriminator on the latent code against a prior (for example N(0, I)). Our variant puts it on the reconstructions, as in GANomaly-like methods. The paper explains this choice and lists the latent version (and the combination of both) as future work.
- *What does "real" mean for the discriminator?* Only normal windows exist in training, so "real" means "real normal window". The discriminator never sees slow data.
- *Why unbounded output and not a sigmoid?* With the hinge loss the discriminator outputs a real-valued score; it is penalised only when real windows score below 1 or reconstructions above -1.
- *Does the AAE have more parameters at test time?* No. The discriminator is discarded after training; the deployed models are identical in size.
- *Batch normalisation with spectral normalisation?* BN is used from the second block, spectral normalisation on all layers including the linear output.

### Slide 12: AAE (2/2): the adversarial game

**Say.**
The discriminator is trained with the hinge loss: it is penalised only when a real window scores below 1 or a reconstruction scores above minus 1. The generator, that is encoder and decoder, minimises the reconstruction loss minus lambda-adv times the average discriminator score of the reconstructions. So it is rewarded when its reconstructions look real. We fix lambda-rec to 1, since only the ratio matters, and tune lambda-adv. To keep the game stable, all discriminator layers use spectral normalisation, which bounds the Lipschitz constant: a critic that is too strong gives vanishing gradients, one that is too weak gives no signal. The intuition is in the green box: the discriminator only ever sees normal windows as real, so it pulls reconstructions towards normal behaviour. For a normal input this costs almost nothing. For a slow input, the reconstruction stays normal-looking and moves away from the input, so the error grows and the anomaly emerges more clearly.

**Deeper notes and likely questions.**
- *Why hinge loss and not the original GAN log-loss?* The hinge loss (geometric GAN) is a standard stable choice, used with spectral normalisation in SN-GAN; it avoids saturation of the log-loss.
- *Why the minus sign in L_G?* The generator minimises -D(X_hat), that is, maximises the critic score of its reconstructions.
- *Could the adversarial term hurt reconstruction?* Yes, if it is too strong. Validation shows it: with lambda-adv = 0.003, validation PR-AUC drops by more than 0.1. A weak term (0.0003) is needed.
- *What is spectral normalisation exactly?* Each weight matrix is divided by its largest singular value (estimated by power iteration), so each layer is 1-Lipschitz and the discriminator is Lipschitz-bounded.
- *Does the adversarial term replace the reconstruction loss?* No, it is added. The model is still an autoencoder trained to reconstruct.

### Slide 13: AAE: validation protocol

**Say.**
The AAE validation is the second stage of the protocol. The AAE inherits the window length, the latent size and the encoder filters from the AE stage, so the architecture is identical by construction. We searched only the adversarial hyperparameters: the adversarial weight lambda-adv, the discriminator learning-rate factor f-D and the number of warm-up epochs. Three values times two times two gives 12 configurations, each trained with the same three seeds, so 36 runs. The selection rule is the same as for the AE: mean validation PR-AUC, then standard deviation, then ROC-AUC, with the same split, score and threshold rule. Why two stages? If the AAE could also change the window, the latent size or the width, a gain could come from a bigger or different network instead of from the adversarial term. And, as before, the test set plays no role in either stage.

**Deeper notes and likely questions.**
- *Isn't it unfair that the AAE has extra hyperparameters to tune?* The AAE gets 12 additional configurations, while the AE was tuned over 18. Both share the same validation budget per run (300 epochs, 3 seeds). The architecture choice was made on the AE, so if anything it favours the AE.
- *What if the best architecture for the AAE is different?* Possibly, but searching it would break the controlled comparison. The question is whether the adversarial term helps *this* architecture.
- *Same threshold rule?* Yes, max-F1 on validation, per trained model.

### Slide 14: AAE: validated hyperparameters

**Say.**
The plot shows the mean validation PR-AUC of the 12 configurations. The adversarial weight dominates: every configuration with lambda-adv 0.003 falls below 0.79, so a strong adversarial term hurts. The best is the weakest weight, 0.0003. The discriminator learning-rate factor is also clear: the slower discriminator, f-D 0.1, is better in all six pairs of otherwise equal configurations. The warm-up has a small effect. The selected configuration is lambda-adv 0.0003, f-D 0.1 and 20 warm-up epochs, with a validation PR-AUC of 0.903 plus or minus 0.022, very close to the same setting without warm-up, 0.898. Note that on validation the AAE mean is practically the same as the AE, 0.902, but with half the standard deviation.

**Deeper notes and likely questions.**
- *If validation PR-AUC is the same, why is the AAE better on test?* The validation means are close, but the AAE is more stable across seeds (std 0.022 vs 0.048). On test, with five seeds and a paired comparison, the AAE wins on every seed. Validation and test are different interleaved samples, and the selection was made blind to the test set.
- *Why does a strong adversarial term hurt?* Presumably the reconstructions are then pushed away from the input itself, also for normal windows, so normal scores rise and the separation shrinks.
- *Why is a slower discriminator better?* With the same learning rate the critic can win too quickly and its gradients become less informative. A slower critic (learning rate 1e-4) gives a smoother signal. It is not a standard rule; it was simply the better option in validation.
- *Why choose warm-up if it barely matters?* The selection rule picked it (0.903 vs 0.898, with lower std 0.022 vs 0.029). It also makes the early phase identical to the AE.
- *Sensitivity plots?* `reports/figures/sensitivity_aae_*.png` show the effect of each hyperparameter separately.

### Slide 15: AAE: training methodology

**Say.**
Each training batch performs two updates. First the discriminator step: we compute the reconstructions without gradient and update the discriminator on the hinge loss, real windows against reconstructions. Then the generator step: with the discriminator fixed, we update encoder and decoder on the combined loss. The encoder and decoder use exactly the same optimiser, learning rate, weight decay, clipping, batch size and 300-epoch budget as the AE. The discriminator has its own Adam optimiser, with betas 0.5 and 0.999, and a learning rate ten times smaller. During the first 20 warm-up epochs the adversarial weight is zero: the reconstructions become reasonable first, while the discriminator already learns. Early stopping uses the same criterion as the AE, but starts only after the warm-up, so the restored weights are always adversarially trained.

**Deeper notes and likely questions.**
- *Why compute reconstructions without gradient in the discriminator step?* That step must update only the discriminator; detaching avoids computing useless gradients through the autoencoder.
- *How many discriminator updates per generator update?* One (`discriminator_updates_per_gen: 1`).
- *Why must early stopping start after the warm-up?* Otherwise the best checkpoint could be an epoch from the warm-up, i.e. a plain AE, and we would be comparing an AE with an AE.
- *Three stabilisers, in summary:* hinge loss and spectral normalisation (bounded critic), slower critic learning rate (f-D = 0.1), warm-up.
- *Training cost?* About 185 seconds per run versus about 107 seconds for the AE (two forward/backward passes per batch). Mean best epoch about 275.

---

## Part 4: Results (Speaker 4)

### Slide 16: Test results

**Say.**
Here are the test results, mean and standard deviation over five seeds, with the same architecture, score and threshold rule. The test set has 952 normal and 560 slow windows. The AAE improves the ROC-AUC from 0.813 to 0.876, plus 0.063, and the PR-AUC from 0.809 to 0.852, plus 0.043. Both models are above 0.80 on both metrics. At the calibrated threshold the gain comes from recall, from 0.68 to 0.77, at essentially unchanged precision, around 0.71. The standard deviation over seeds decreases for every metric. The table below shows the paired comparison: with the same seed, the AAE is better in ROC-AUC, PR-AUC and F1 on all five seeds. The gains are largest where the AE was weakest, for example seed 17, plus 0.098 in ROC-AUC. So the improvement does not depend on a lucky seed.

**Deeper notes and likely questions.**
- *Is the difference statistically significant?* We did not run a formal test. With 5 paired seeds and the AAE winning on all 5 for three metrics, a sign test gives p = 1/32 ≈ 0.03 (one-sided) per metric. The paper reports it as consistent across seeds rather than as a significance claim.
- *Why is precision unchanged but recall higher?* The AAE flags more of the mildly slowed windows (see the last slide) without adding false alarms in proportion.
- *Random baseline?* PR-AUC of a random detector = fraction of slow windows in test = 0.37.
- *Other metrics?* `reports/tables/*_final_metrics.csv` also contains accuracy, specificity, MCC, Cohen's kappa, balanced accuracy, and the confusion matrix per seed. For seed 7: AE TP 410, FP 194; AAE TP 438, FP 117.
- *Thresholds?* Mean AE threshold 0.0116, AAE 0.0112.

### Slide 17: Training dynamics: AE vs AAE losses

**Say.**
This slide compares the losses for seed 7. On the left, the reconstruction error on the normal validation windows, in log scale. The two models follow almost the same curve during the 20 warm-up epochs, marked by the dashed line, and then converge to a similar error. Averaged over the five seeds, the best validation error is 0.0086 for the AE and 0.0089 for the AAE. So the adversarial term does not make normal windows harder to reconstruct: the AAE is not winning by being a better reconstructor in general. On the right, the adversarial term of the AAE, minus the mean discriminator score of the reconstructions. It stays positive, so the discriminator still recognises the reconstructions, but it decreases, from 1.75 during the warm-up to 1.31 in the last 20 epochs, averaged over the seeds. The reconstructions become progressively closer to real normal windows.

**Deeper notes and likely questions.**
- *Why does the adversarial term rise right after epoch 0?* During the warm-up the discriminator learns but the generator ignores it, so the critic gets better at spotting reconstructions and the term grows; once lambda-adv is switched on, the generator starts to reduce it.
- *The adversarial curve is noisy: is training unstable?* The oscillations are typical of adversarial training, but they stay bounded (no divergence) thanks to the hinge loss, spectral normalisation and the slow critic. The validation reconstruction error is smooth.
- *Why did the AE stop at epoch 232 for seed 7?* Its validation loss did not improve by 1e-5 for 25 epochs after the best epoch, 207. The AAE ran until epoch 300 (best 297).
- *Is a similar validation MSE a contradiction with better detection?* No: detection depends on the gap between normal and slow errors, not on the normal error alone.

### Slide 18: Reconstruction examples

**Say.**
Here is a qualitative example from the test set, seed 7. We took the normal window and the slow window with the median AE score, so they are typical, not chosen in favour of the AAE. We show the three channels whose error grows most on slow windows: quaternion components of IMU 4 and IMU 7. On the normal window, top row, both models follow the shape of the input. On the slow window, bottom row, both models produce smooth, normal-looking trajectories that miss the level and the timing of the input. This is exactly what we expect: the models only know how to produce normal movements. The scores are in the table: the normal window scores below both thresholds, the slow window above both. The anomaly shows up as a mismatch of pace, not of range.

**Deeper notes and likely questions.**
- *Why does the AAE look worse on the normal window in some channels (for example IMU 7, q3)?* This is a single window and three channels out of 85; the score averages all channels. On this window the AAE score (0.0094) is actually lower than the AE score (0.0108).
- *Why quaternion channels?* They are smooth, highly autocorrelated orientation signals, so a change in timing produces a clear mismatch. They were selected as the channels whose error grows most on slow windows.
- *Isn't one example cherry-picking?* We chose the window by median AE score, a rule that does not depend on the AAE. The quantitative evidence is in the previous and next slides.

### Slide 19: Score distributions

**Say.**
Now the distributions of the scores on the test set, seed 7, in log scale, with the threshold calibrated on validation. The normal windows, in blue, form a single mode at low error. The slow windows, in red, split into two groups. One group, the isolated peak on the right, lies far above every normal window: both models detect it easily. The other group overlaps the normal mode, and this is where the detectors make their mistakes. Comparing the two panels, the AAE reconstructs normal windows with a slightly smaller error, its normal mode is shifted to the left, and its threshold is lower: 0.0127 against 0.0137. On this seed the ROC-AUC goes from 0.849 to 0.914. The natural question is: which slow windows are in the overlapping group, and which in the isolated peak? The last slide answers it.

**Deeper notes and likely questions.**
- *Why seed 7?* It is the best of the five seeds for both models; the analysis on seed 42 (in `paper/data/*_seed42.dat` and `reports/figures/diagnosis/`) shows the same structure.
- *Why log scale?* The scores span more than an order of magnitude (about 0.006 to 0.1).
- *Could a better threshold fix the overlap?* No: the threshold only moves the trade-off between false alarms and misses. The overlap is a ranking problem, measured by the AUCs.

### Slide 20: Where the adversarial term pays off

**Say.**
This is figure 7 of our paper. Each point is a slow test window, placed at its position in the slow recording; blue is the AE score, red the AAE score. The dashed lines are the thresholds, the dotted line is the highest score of any normal test window. After sample 22,528, on the right, is the late part, where the action steps last 160 samples: the robot is strongly slowed down. There, 252 of the 560 slow windows are above every normal window for both models, with ROC-AUC 1 on every seed: the two models are equivalent. So the whole difference comes from the early part, where the slowdown is mild. There, on seed 7, 60% of the slow windows exceed the AAE threshold, against 51% for the AE, and over the five seeds the ROC-AUC on the early part goes from 0.660 to 0.774. To conclude: under a controlled comparison, a weak adversarial term on the reconstructions improves the detector exactly where the anomaly is subtle, without making normal windows harder to reconstruct. The early part remains the hard case for both. Thank you.

**Deeper notes and likely questions.**
- *Why is the gain only on the early part?* On the late part the problem is already solved by the AE (perfect separation), so there is nothing to gain. On the early part the slow windows look locally like normal ones; a plain AE with this capacity learns to rebuild many local patterns, including some that occur in mildly slowed movements. The discriminator pushes reconstructions towards normal ones, which widens the gap on these windows.
- *On seed 7 the AAE errors on early slow windows look similar to the AE ones: where does the gain come from?* From the normal side: the AAE reconstructs normal windows with smaller error, so its threshold is lower (0.0127 vs 0.0137) and more early slow windows exceed it. What improves is the separation between normal and mildly slowed windows. On other seeds the early slow scores also rise (median early slow score in `paper/data/segments.dat`).
- *Per-seed early-part ROC-AUC (AE to AAE):* 42: 0.606 to 0.731; 123: 0.712 to 0.794; 7: 0.726 to 0.843; 5: 0.718 to 0.790; 17: 0.536 to 0.713. Late part: 1.000 for both on every seed.
- *Why exactly sample 22,528?* It is the chunk boundary (22 x 1024) closest to the point where the action segments become longer (about sample 22,500).
- *Is the early part detectable at all?* EDA shows a model-free indicator (action duration) separates the first half with ROC-AUC about 0.88, but it uses the action column, which the models do not see. From the physical signals alone the early part is genuinely harder.
- *Limitations and future work:* the early part is still partly missed; an error averaged over 85 channels and 64 steps leaves little margin. Future work in the paper: (1) forecasting models (recurrent or temporal convolutional) whose prediction error may be more sensitive to a change of pace; (2) the original latent-space AAE, and its combination with the data-space discriminator, with the same split, score protocol and validation budget.
