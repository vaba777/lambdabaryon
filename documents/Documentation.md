

### Code and Task Documentation Machine Learning for Lambda Baryon

#### Variables

| Variable | Description |
|----------|-------------|
| `massCand` | Invariant mass of the Λb candidate |
| `ptLb`, `ptLc` | pT of the Λb and of the Λc |
| `pt_Prong0`, `pt_Prong1` | pT of the two Λb daughters (Λc and π) |
| `d0_Prong0`, `d0_Prong1` | Impact parameters of those two daughters: how far each track passes from the primary vertex |
| `Prodd0` | `d0_Prong0 × d0_Prong1`; real displaced decays tend to give large negative values (opposite signs) |
| `dca` | Distance of closest approach between the two Λb daughters |
| `cosThetaStar` | Cosine of a daughter's angle to the Λb flight direction, in the Λb rest frame |
| `Ct` | Proper decay length (c × proper decay time) |
| `NormDL` | Decay length divided by its uncertainty |
| `ImpPar` | Impact parameter of the reconstructed Λb itself |
| `cosp`, `cospXY` | Cosine of the pointing angle (between the candidate's momentum and its flight line), in 3D and in the transverse plane |
| `pt_Prong0Lc`, `pt_Prong1Lc` | pT of the two Λc daughters (p and K⁰s) |
| `d0_Prong0Lc`, `d0_Prong1Lc` | Impact parameters of those two Λc daughters |
| `cosv0pointinganglexyLc` | Transverse pointing-angle cosine of the K⁰s (the "V0") |
| `normalizedv0decaylengthxyLc` | Transverse K⁰s decay length divided by its uncertainty |


 

#### Classification
 

What was used for similar projects in the literature is Tree Ensemble and Neural Network methods 


First one will be a ensemble tree Gradient Boosting Classifier
XG Boost is just a "optimized" version of the Gradient Boosting Tree method

**First attempt**
[GradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html#sklearn.ensemble.GradientBoostingClassifier) from the scikit learn Pythoin library

We need to decide on `n_estimators` which is the number of trees we want to use and the 
`learning rate` for the Descent Gradient algorithm.\
For trees, we also need to think about how to decide on split conditions and decide for a loss-function to optimize.\

Decided to continue with [HistGradientBoostingClassifier](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html#sklearn.ensemble.HistGradientBoostingClassifier) because it is way more efficient. It bins the raw values into n=256 bins. Otherwise nothing changes.\
For classification only the `log-loss` function is available.

#### Without cross-validation

[AUC (Area Under the Receiver Operating Characteristic Curve)](https://developers.google.com/machine-learning/crash-course/classification/roc-and-auc):\
Our AUC might always be high because background data is so much more so that the algorithm will correctly classify most of it but what we are interested in is signal.

Average Precision = $\sum_n (R_n - R_{n-1}) \cdot P_n$

$P_n=\frac{T_p}{T_p + F_p}$\
$R_n=\frac{T_P}{T_p + F_n}$

| Number of background datapoints | Val AUC | Avg precision |
|--------------------------------:|--------:|--------------:|
| 10,000    | 0.9981 | 0.6404 |
| 50,000    | 0.9970 | 0.7155 |
| 200,000   | 0.9925 | 0.7272 |
| 1,000,000 | 0.9935 | 0.7499 |
| 1,500,000 | 0.9887 | 0.7367 |


#### Added Cross-Validation
Output of K=5 fold cross-validation classification simualted over 50 different hyperparameter combinations 
for max_iter (the amount of trees we ensemble over), learning rate (for the gradient descent of the Loss), and the max_depth ()

| Run | max_iter | learning_rate | max_depth | AP (mean ± std) |
|----:|---------:|--------------:|----------:|----------------:|
| 1 | 247 | 0.1988 | 6 | 0.7122 ± 0.0154 |
| 2 | 279 | 0.0331 | 8 | 0.6650 ± 0.0167 |
| 3 | 330 | 0.2100 | 6 | 0.7297 ± 0.0181 |
| 4 | 420 | 0.0609 | 7 | 0.7212 ± 0.0197 |
| 5 | 417 | 0.0393 | 7 | 0.7015 ± 0.0194 |
| 6 | 211 | 0.0621 | 7 | 0.6835 ± 0.0190 |
| 7 | 122 | 0.0274 | 4 | 0.3753 ± 0.0409 |
| 8 | 416 | 0.0200 | 6 | 0.6312 ± 0.0262 |
| 9 | 490 | 0.1070 | 8 | 0.7409 ± 0.0172 |
| 10 | 277 | 0.1198 | 6 | 0.7141 ± 0.0266 |
| 11 | 329 | 0.0116 | 8 | 0.4323 ± 0.0413 |
| 12 | 322 | 0.0386 | 7 | 0.6793 ± 0.0180 |
| 13 | 180 | 0.0101 | 7 | 0.1821 ± 0.0035 |
| 14 | 322 | 0.0213 | 9 | 0.6410 ± 0.0134 |
| 15 | 208 | 0.0578 | 4 | 0.5873 ± 0.0284 |
| 16 | 423 | 0.0283 | 5 | 0.6312 ± 0.0284 |
| 17 | 362 | 0.1564 | 8 | 0.7381 ± 0.0196 |
| 18 | 435 | 0.0331 | 5 | 0.6518 ± 0.0257 |
| 19 | 375 | 0.1517 | 7 | 0.7307 ± 0.0168 |
| 20 | 465 | 0.0161 | 7 | 0.6348 ± 0.0172 |
| 21 | 421 | 0.1704 | 3 | 0.6581 ± 0.0218 |
| 22 | 422 | 0.0142 | 3 | 0.4470 ± 0.0395 |
| 23 | 467 | 0.0137 | 8 | 0.6214 ± 0.0201 |
| 24 | 397 | 0.0315 | 8 | 0.6914 ± 0.0200 |
| 25 | 355 | 0.0131 | 7 | 0.5496 ± 0.0245 |
| 26 | 310 | 0.2247 | 6 | 0.7255 ± 0.0144 |
| 27 | 386 | 0.0552 | 3 | 0.5700 ± 0.0272 |
| 28 | 461 | 0.0721 | 6 | 0.7178 ± 0.0184 |
| 29 | 267 | 0.1978 | 3 | 0.6334 ± 0.0222 |
| 30 | 420 | 0.0599 | 4 | 0.6454 ± 0.0138 |
| 31 | 153 | 0.0215 | 8 | 0.2812 ± 0.0384 |
| 32 | 348 | 0.1502 | 7 | 0.7294 ± 0.0113 |
| 33 | 209 | 0.0874 | 7 | 0.7016 ± 0.0154 |
| 34 | 278 | 0.1082 | 9 | 0.7225 ± 0.0180 |
| 35 | 155 | 0.1091 | 3 | 0.5419 ± 0.0364 |
| 36 | 477 | 0.0393 | 5 | 0.6749 ± 0.0156 |
| 37 | 290 | 0.0524 | 9 | 0.7012 ± 0.0225 |
| 38 | 484 | 0.0105 | 3 | 0.4202 ± 0.0436 |
| 39 | 425 | 0.0124 | 8 | 0.5868 ± 0.0184 |
| 40 | 296 | 0.0786 | 7 | 0.7052 ± 0.0215 |
| 41 | 367 | 0.0263 | 5 | 0.6166 ± 0.0317 |
| 42 | 471 | 0.0144 | 7 | 0.6263 ± 0.0189 |
| 43 | 191 | 0.0272 | 8 | 0.5852 ± 0.0179 |
| 44 | 438 | 0.0745 | 8 | 0.7301 ± 0.0154 |
| 45 | 147 | 0.0508 | 4 | 0.5323 ± 0.0300 |
| 46 | 168 | 0.0261 | 9 | 0.5382 ± 0.0293 |
| 47 | 327 | 0.0190 | 4 | 0.5144 ± 0.0218 |
| 48 | 490 | 0.2315 | 6 | 0.7299 ± 0.0207 |
| 49 | 289 | 0.0198 | 7 | 0.5936 ± 0.0251 |
| 50 | 240 | 0.0131 | 3 | 0.2690 ± 0.0370 |


**Pearson Correlation between the different hyperparameters and average precision:**\

|Hyperparameter| Pearson Correlation with Average Precision|
|----:|---------:|--------------:|
|max_iter | 0.4086224375316269|
|learning_rate| 0.5243175830104452|
|max_depth| 0.29590144627211323|
