# Neural Networks Lab 3 - Task 1: Visualization & Analysis Report
**Single Layer Perceptron & Adaline Classifiers on Penguin Classification**

---

## 1. Executive Summary & Experimental Methodology

This report fulfills all requirements of **Task 1 (Lab 3: Perceptron & Adaline)**. The objective is to design, train, evaluate, and analyze linear neural network classifiers capable of discriminating between pairs of penguin species using two selected features.

```mermaid
flowchart LR
    A["Raw Dataset\n(penguins.csv)"] --> B["Preprocess & Impute\n(Mean/Mode)"]
    B --> C["Select 2 Classes & 2 Features\n(Encode Categorical)"]
    C --> D["Stratified Split\n30 Train / 20 Test per Class"]
    D --> E["Standardization\n(Z-Score Scaling)"]
    E --> F["Model Training\n(Perceptron or Adaline)"]
    F --> G["Evaluation\n(Confusion Matrix & Accuracy)"]
    F --> H["Single Sample\nClassification Test"]
    F --> I["Decision Boundary\nVisualization"]
```

### Dataset & Preprocessing Pipeline
* **Dataset:** 150 total records (50 samples each for `Adelie`, `Chinstrap`, and `Gentoo`) with 5 measured features: `CulmenLength`, `CulmenDepth`, `FlipperLength`, `OriginLocation`, and `BodyMass`.
* **Missing Value Imputation:** Handled without dropping any rows (numerical features filled with column means; categorical features filled with mode).
* **Categorical Feature Encoding:** `OriginLocation` (`Biscoe`, `Dream`, `Torgersen`) converted into numeric category codes $[0, 1, 2]$.
* **Data Splitting:** Each class is partitioned into **30 training samples** and **20 test samples** ($N_{train} = 60$, $N_{test} = 40$).
* **Feature Standardization:** Features are scaled using the training mean $\mu$ and standard deviation $\sigma$ via $z = \frac{x - \mu}{\sigma}$. Test samples and single test samples are normalized using this exact training distribution.

---

## 2. Part I: Single Layer Perceptron Experiments

The Perceptron iteratively adjusts weights on misclassified training samples using the rule:
$$w \leftarrow w + \eta \cdot (d - y) \cdot x, \quad b \leftarrow b + \eta \cdot (d - y)$$
where $y = \text{signum}(w^T x + b) \in \{-1, +1\}$.

---

### Experiment 1: Adelie vs. Chinstrap (`CulmenLength` & `CulmenDepth`)
**Category:** Excellent (100.0% Test Accuracy)

![Experiment 1 Perceptron](images/exp1_perceptron_Adelie_Chinstrap_CulmenLength_CulmenDepth.png)

* **Hyperparameters:** Learning Rate $\eta = 0.01$, Epochs $m = 50$, Use Bias = `True`.
* **Learned Parameters:** $w = [-0.0381, 0.0242]$, $b = -0.0075$.
* **Decision Line Equation:** $-0.04 \cdot x_1 + 0.02 \cdot x_2 - 0.01 = 0$.
* **Confusion Matrix ($N = 40$):**
  $$\begin{pmatrix} 20 & 0 \\ 0 & 20 \end{pmatrix} \quad \implies \quad \text{Accuracy} = 100.00\%$$
* **Single Sample Test:** Input $[38.5\text{ mm}, 18.0\text{ mm}] \implies \mathbf{Adelie}$ (Target = $+1$).

> [!NOTE]
> **Discriminability Analysis:**
> `CulmenLength` and `CulmenDepth` provide an outstanding separation space for Adelie and Chinstrap. Adelie penguins feature significantly shorter bills ($\approx 38.8\text{ mm}$) compared to Chinstrap penguins ($\approx 48.8\text{ mm}$), while their bill depths are comparable. This creates two horizontally separated point clouds with a wide margin, allowing the Perceptron to converge quickly to zero training errors and achieve perfect test set generalization.

---

### Experiment 2: Adelie vs. Gentoo (`CulmenLength` & `FlipperLength`)
**Category:** Excellent (100.0% Test Accuracy)

![Experiment 2 Perceptron](images/exp2_perceptron_Adelie_Gentoo_CulmenLength_FlipperLength.png)

* **Hyperparameters:** Learning Rate $\eta = 0.01$, Epochs $m = 50$, Use Bias = `True`.
* **Learned Parameters:** $w = [-0.0378, -0.0401]$, $b = -0.0053$.
* **Decision Line Equation:** $-0.04 \cdot x_1 - 0.04 \cdot x_2 - 0.01 = 0$.
* **Confusion Matrix ($N = 40$):**
  $$\begin{pmatrix} 20 & 0 \\ 0 & 20 \end{pmatrix} \quad \implies \quad \text{Accuracy} = 100.00\%$$
* **Single Sample Test:** Input $[46.0\text{ mm}, 215.0\text{ mm}] \implies \mathbf{Gentoo}$ (Target = $-1$).

> [!NOTE]
> **Discriminability Analysis:**
> Gentoo penguins are morphologically distinct from Adelie penguins in both bill length and flipper length. Gentoo penguins possess large flippers ($>210\text{ mm}$) and long culmens ($>47\text{ mm}$), whereas Adelie flippers rarely exceed $195\text{ mm}$. The feature vectors form distinct clusters in opposite diagonal quadrants, providing a substantial margin and $100\%$ accuracy.

---

### Experiment 3: Chinstrap vs. Gentoo (`CulmenLength` & `FlipperLength`)
**Category:** Good (100.0% Test Accuracy)

![Experiment 3 Perceptron](images/exp3_perceptron_Chinstrap_Gentoo_CulmenLength_FlipperLength.png)

* **Hyperparameters:** Learning Rate $\eta = 0.01$, Epochs $m = 50$, Use Bias = `True`.
* **Learned Parameters:** $w = [0.0084, -0.0717]$, $b = 0.0089$.
* **Decision Line Equation:** $0.01 \cdot x_1 - 0.07 \cdot x_2 + 0.01 = 0$.
* **Confusion Matrix ($N = 40$):**
  $$\begin{pmatrix} 20 & 0 \\ 0 & 20 \end{pmatrix} \quad \implies \quad \text{Accuracy} = 100.00\%$$
* **Single Sample Test:** Input $[50.0\text{ mm}, 195.0\text{ mm}] \implies \mathbf{Chinstrap}$ (Target = $+1$).

> [!NOTE]
> **Discriminability Analysis:**
> Chinstrap and Gentoo have overlapping bill lengths ($\approx 48\text{--}50\text{ mm}$), so `CulmenLength` alone provides minimal separation. However, `FlipperLength` creates a decisive vertical separation ($w_2 = -0.0717 \gg w_1 = 0.0084$). The resulting decision line is nearly horizontal, relying almost entirely on flipper length to separate the two species.

---

### Experiment 4: Chinstrap vs. Gentoo (`CulmenLength` & `CulmenDepth`)
**Category:** Moderate (97.5% Test Accuracy)

![Experiment 4 Perceptron](images/exp4_perceptron_Chinstrap_Gentoo_CulmenLength_CulmenDepth.png)

* **Hyperparameters:** Learning Rate $\eta = 0.01$, Epochs $m = 50$, Use Bias = `True`.
* **Learned Parameters:** $w = [-0.0123, 0.0734]$, $b = 0.0094$.
* **Decision Line Equation:** $-0.01 \cdot x_1 + 0.07 \cdot x_2 + 0.01 = 0$.
* **Confusion Matrix ($N = 40$):**
  $$\begin{pmatrix} 20 & 0 \\ 1 & 19 \end{pmatrix} \quad \implies \quad \text{Accuracy} = 97.50\%$$
* **Single Sample Test:** Input $[48.0\text{ mm}, 16.5\text{ mm}] \implies \mathbf{Chinstrap}$ (Target = $+1$).

> [!NOTE]
> **Discriminability Analysis:**
> Gentoo penguins have shallower bills ($\approx 15\text{ mm}$) than Chinstrap penguins ($\approx 18.4\text{ mm}$), but biological variance causes boundary proximity. A single Gentoo sample with an unusually deep bill falls slightly across the boundary line, resulting in 1 False Positive ($97.5\%$ accuracy).

---

### Experiment 5: Adelie vs. Chinstrap (`FlipperLength` & `BodyMass`)
**Category:** Poor / Bad (82.5% Test Accuracy)

![Experiment 5 Perceptron](images/exp5_perceptron_Adelie_Chinstrap_FlipperLength_BodyMass.png)

* **Hyperparameters:** Learning Rate $\eta = 0.01$, Epochs $m = 50$, Use Bias = `True`.
* **Learned Parameters:** $w = [-0.0402, 0.0175]$, $b = 0.0076$.
* **Decision Line Equation:** $-0.04 \cdot x_1 + 0.02 \cdot x_2 + 0.01 = 0$.
* **Confusion Matrix ($N = 40$):**
  $$\begin{pmatrix} 17 & 3 \\ 4 & 16 \end{pmatrix} \quad \implies \quad \text{Accuracy} = 82.50\%$$
* **Single Sample Test:** Input $[190.0\text{ mm}, 3700.0\text{ g}] \implies \mathbf{Adelie}$ (Target = $+1$).

> [!WARNING]
> **Discriminability Analysis:**
> Adelie and Chinstrap penguins have almost identical skeletal sizes and weights ($\approx 3700\text{ g}$, flipper $\approx 190\text{--}195\text{ mm}$). When projected onto this 2D plane, data points from both species heavily overlap. The Perceptron cannot linearly separate the training points, oscillating across non-convergent weights and yielding 7 misclassifications on the test set.

---

## 3. Part II: Adaline (Adaptive Linear Neuron) Experiments

Adaline optimizes a continuous linear activation function ($y = w^T x + b$) using the LMS (Widrow-Hoff) gradient descent rule:
$$w \leftarrow w + \eta \cdot (d - y) \cdot x, \quad b \leftarrow b + \eta \cdot (d - y)$$
with threshold stopping on Mean Squared Error: $\text{MSE} = \frac{1}{N} \sum (d_i - y_i)^2 < \text{mse\_threshold}$.

---

### Experiment 6: Adelie vs. Gentoo (`CulmenLength` & `CulmenDepth`)
**Category:** Optimal (100.0% Test Accuracy)

![Experiment 6 Adaline](images/exp6_adaline_Adelie_Gentoo_CulmenLength_CulmenDepth.png)

* **Hyperparameters:** Learning Rate $\eta = 0.01$, MSE Threshold = $0.0001$, Epochs = $50$, Use Bias = `True`.
* **Learned Parameters:** $w = [-0.4735, 0.5367]$, $b = 0.0028$.
* **Decision Line Equation:** $-0.47 \cdot x_1 + 0.54 \cdot x_2 + 0.00 = 0$.
* **Confusion Matrix ($N = 40$):**
  $$\begin{pmatrix} 20 & 0 \\ 0 & 20 \end{pmatrix} \quad \implies \quad \text{Accuracy} = 100.00\%$$
* **Single Sample Test:** Input $[42.0\text{ mm}, 15.0\text{ mm}] \implies \mathbf{Gentoo}$ (Target = $-1$).

> [!TIP]
> **Discriminability Analysis:**
> In addition to achieving $100\%$ accuracy, Adaline produces a stable, balanced boundary line. Because Adaline penalizes continuous prediction magnitude rather than binary step error, the resulting decision line bisects the gap between the two classes with symmetric margins.

---

### Experiment 7: Adelie vs. Chinstrap (`CulmenLength` & `CulmenDepth`)
**Category:** Excellent (97.5% Test Accuracy)

![Experiment 7 Adaline](images/exp7_adaline_Adelie_Chinstrap_CulmenLength_CulmenDepth.png)

* **Hyperparameters:** Learning Rate $\eta = 0.01$, MSE Threshold = $0.0001$, Epochs = $50$, Use Bias = `True`.
* **Learned Parameters:** $w = [-0.9069, 0.2174]$, $b = 0.0028$.
* **Decision Line Equation:** $-0.91 \cdot x_1 + 0.22 \cdot x_2 + 0.00 = 0$.
* **Confusion Matrix ($N = 40$):**
  $$\begin{pmatrix} 20 & 0 \\ 1 & 19 \end{pmatrix} \quad \implies \quad \text{Accuracy} = 97.50\%$$
* **Single Sample Test:** Input $[40.0\text{ mm}, 19.0\text{ mm}] \implies \mathbf{Adelie}$ (Target = $+1$).

> [!NOTE]
> **Discriminability Analysis:**
> The weight vector heavily weights $x_1$ (`CulmenLength`, $w_1 = -0.9069$) compared to $x_2$ (`CulmenDepth`, $w_2 = 0.2174$). This confirms that bill length carries over four times more discriminative power than bill depth for separating Adelie from Chinstrap.

---

### Experiment 8: Chinstrap vs. Gentoo (`CulmenDepth` & `BodyMass`)
**Category:** Optimal (100.0% Test Accuracy)

![Experiment 8 Adaline](images/exp8_adaline_Chinstrap_Gentoo_CulmenDepth_BodyMass.png)

* **Hyperparameters:** Learning Rate $\eta = 0.01$, MSE Threshold = $0.0001$, Epochs = $50$, Use Bias = `True`.
* **Learned Parameters:** $w = [0.4633, -0.5695]$, $b = 0.0016$.
* **Decision Line Equation:** $0.46 \cdot x_1 - 0.57 \cdot x_2 + 0.00 = 0$.
* **Confusion Matrix ($N = 40$):**
  $$\begin{pmatrix} 20 & 0 \\ 0 & 20 \end{pmatrix} \quad \implies \quad \text{Accuracy} = 100.00\%$$
* **Single Sample Test:** Input $[18.0\text{ mm}, 3600.0\text{ g}] \implies \mathbf{Chinstrap}$ (Target = $+1$).

> [!NOTE]
> **Discriminability Analysis:**
> Gentoo penguins have a markedly heavier body mass ($\mu \approx 5076\text{ g}$) and shallower bills ($\mu \approx 14.98\text{ mm}$), whereas Chinstrap penguins are lighter ($\mu \approx 3733\text{ g}$) with deeper bills ($\mu \approx 18.42\text{ mm}$). Both features contribute equally and constructively to separation ($|w_1| \approx |w_2|$), producing a diagonal separation line with zero misclassifications.

---

### Experiment 9: Adelie vs. Gentoo (`OriginLocation` & `CulmenDepth`)
**Category:** Good / Categorical Feature (100.0% Test Accuracy)

![Experiment 9 Adaline](images/exp9_adaline_Adelie_Gentoo_OriginLocation_CulmenDepth.png)

* **Hyperparameters:** Learning Rate $\eta = 0.01$, MSE Threshold = $0.0001$, Epochs = $50$, Use Bias = `True`.
* **Learned Parameters:** $w = [-0.1705, 0.7719]$, $b = 0.0016$.
* **Decision Line Equation:** $-0.17 \cdot x_1 + 0.77 \cdot x_2 + 0.00 = 0$.
* **Confusion Matrix ($N = 40$):**
  $$\begin{pmatrix} 20 & 0 \\ 0 & 20 \end{pmatrix} \quad \implies \quad \text{Accuracy} = 100.00\%$$
* **Single Sample Test:** Input $[0.0\text{ (Biscoe)}, 17.5\text{ mm}] \implies \mathbf{Adelie}$ (Target = $+1$).

> [!NOTE]
> **Discriminability Analysis:**
> `OriginLocation` was preprocessed using categorical label encoding. In the plot, data points are arranged in discrete vertical strips corresponding to the islands. Because Gentoo penguins are found exclusively on Biscoe island while Adelie penguins are distributed across all three islands, bill depth provides the continuous gradient needed to completely isolate Gentoo samples.

---

### Experiment 10: Adelie vs. Chinstrap (`CulmenDepth` & `BodyMass`)
**Category:** Bad / Heavy Overlap (55.0% Test Accuracy)

![Experiment 10 Adaline](images/exp10_adaline_Adelie_Chinstrap_CulmenDepth_BodyMass.png)

* **Hyperparameters:** Learning Rate $\eta = 0.01$, MSE Threshold = $0.0001$, Epochs = $50$, Use Bias = `True`.
* **Learned Parameters:** $w = [0.0385, 0.0617]$, $b = 0.0008$.
* **Decision Line Equation:** $0.04 \cdot x_1 + 0.06 \cdot x_2 + 0.00 = 0$.
* **Confusion Matrix ($N = 40$):**
  $$\begin{pmatrix} 13 & 7 \\ 11 & 9 \end{pmatrix} \quad \implies \quad \text{Accuracy} = 55.00\%$$
* **Single Sample Test:** Input $[17.5\text{ mm}, 3800.0\text{ g}] \implies \mathbf{Adelie}$ (Target = $+1$).

> [!WARNING]
> **Discriminability Analysis:**
> This combination exhibits the poorest performance across all experiments ($55.0\%$, barely above random chance). The mean body mass of Adelie ($3700\text{ g}$) and Chinstrap ($3733\text{ g}$) differ by less than $1\%$, and bill depths overlap heavily ($18.3\text{ mm}$ vs $18.4\text{ mm}$). Because the clusters occupy the same spatial region, no linear hyperplane can separate them.

---

## 4. Comprehensive Performance Synthesis

| Exp # | Algorithm | Class Pair | Feature 1 | Feature 2 | Accuracy | Performance Level | Key Discriminator |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **Perceptron** | Adelie vs Chinstrap | CulmenLength | CulmenDepth | **100.0%** | Excellent | `CulmenLength` |
| **#2** | **Perceptron** | Adelie vs Gentoo | CulmenLength | FlipperLength | **100.0%** | Excellent | Both features |
| **#3** | **Perceptron** | Chinstrap vs Gentoo | CulmenLength | FlipperLength | **100.0%** | Excellent | `FlipperLength` |
| **#4** | **Perceptron** | Chinstrap vs Gentoo | CulmenLength | CulmenDepth | **97.5%** | Moderate/Good | `CulmenDepth` |
| **#5** | **Perceptron** | Adelie vs Chinstrap | FlipperLength | BodyMass | **82.5%** | Poor | None (Morphological overlap) |
| **#6** | **Adaline** | Adelie vs Gentoo | CulmenLength | CulmenDepth | **100.0%** | Optimal | Both features |
| **#7** | **Adaline** | Adelie vs Chinstrap | CulmenLength | CulmenDepth | **97.5%** | Excellent | `CulmenLength` |
| **#8** | **Adaline** | Chinstrap vs Gentoo | CulmenDepth | BodyMass | **100.0%** | Optimal | Both features |
| **#9** | **Adaline** | Adelie vs Gentoo | OriginLocation | CulmenDepth | **100.0%** | Optimal | `CulmenDepth` + Island |
| **#10** | **Adaline** | Adelie vs Chinstrap | CulmenDepth | BodyMass | **55.0%** | Bad | None (Severe overlap) |

---

## 5. Algorithmic Comparison: Perceptron vs. Adaline

```mermaid
graph TD
    A["Linear Binary Classifiers"] --> B["Perceptron"]
    A --> C["Adaline (Adaptive Linear Neuron)"]
    
    B --> B1["Output: Hard Threshold signum(v)"]
    B --> B2["Loss: Discrete Classification Error (d - y)"]
    B --> B3["Update: Only on misclassified samples"]
    B --> B4["Convergence: Stops at FIRST separating plane"]
    
    C --> C1["Output: Linear Activation y = v"]
    C --> C2["Loss: Continuous Mean Squared Error (MSE)"]
    C --> C3["Update: Every sample via LMS Gradient Descent"]
    C --> C4["Convergence: Minimizes MSE, optimal margin"]
```

1. **Error Signal Nature:** The Perceptron only updates weights when a sample is misclassified ($y \neq d$). Adaline updates weights on every single sample based on the continuous deviation ($d - w^Tx - b$), capturing how confident or far the prediction was from the target.
2. **Margin Stability:** When classes are linearly separable, the Perceptron stops as soon as it reaches 0 errors, which often leaves the decision boundary close to training points. Adaline continues optimizing weights toward the global MSE minimum, producing a more centered boundary that generalizes better to test samples.
3. **Behavior on Overlapping Data:** On non-separable pairs (such as `FlipperLength` & `BodyMass` for Adelie vs Chinstrap), the Perceptron oscillates indefinitely if max epochs is not set. Adaline converges toward the minimum mean squared error surface and halts once the MSE difference reaches the threshold.

---

## 6. Final Conclusion & Highest Accuracy Features

> [!IMPORTANT]
> ### Deliverable Question: Which features achieved the highest accuracy?
> Based on our systematic evaluations across all class pairs:
> 1. **`CulmenLength` and `CulmenDepth`** achieved the highest overall accuracy ($100.0\%$ for Perceptron, $100.0\%$ and $97.5\%$ for Adaline). Bill dimensions capture fundamental dietary and evolutionary adaptations that sharply differentiate Adelie from both Chinstrap and Gentoo.
> 2. **`CulmenLength` and `FlipperLength`** also achieved sustained $100.0\%$ accuracy across multiple class pairs, particularly when classifying Gentoo (which has disproportionately long flippers).
> 3. Conversely, **`FlipperLength` and `BodyMass`** (or `CulmenDepth` and `BodyMass`) for Adelie vs. Chinstrap yielded the lowest accuracy ($55.0\%\text{--}82.5\%$) due to near-identical body sizes.
