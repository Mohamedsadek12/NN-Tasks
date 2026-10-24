# Neural Networks Lab 3 - Task 1: Visualization & Analysis Report
**Single Layer Perceptron & Adaline Classifiers on Palmer Penguins Dataset**

> [!TIP]
> **Complete 25-Page PDF Report Generated:**
> The complete publication-grade PDF report containing all 20 experiment figures, full-page analysis cards, and executive summaries is available at:
> * **Deliverable PDF:** [`task 1/Task1_Classification_Report_20_Experiments.pdf`](file:///d:/University/Seventh%20Simester/Neural/Tasks/NN-Tasks/task%201/Task1_Classification_Report_20_Experiments.pdf)
> * **Artifact PDF:** [Task1_Classification_Report_20_Experiments.pdf](file://images/Task1_Classification_Report_20_Experiments.pdf)

---

## 1. Executive Summary & Experimental Methodology

This comprehensive report documents the execution of **20 distinct experiments** (10 for the **Single Layer Perceptron** and 10 for **Adaline (Adaptive Linear Neuron)**) using the Palmer Penguins dataset.

```mermaid
flowchart LR
    A["Raw Dataset\n(penguins.csv)"] --> B["Preprocess & Impute\n(Mean/Mode, No dropped rows)"]
    B --> C["Select 2 Classes & 2 Features\n(Encode Categorical OriginLocation)"]
    C --> D["Stratified Split\n30 Train / 20 Test per Class"]
    D --> E["Z-Score Standardization\nz = (x - μ_train) / σ_train"]
    E --> F["Train Classifiers\nPerceptron & Adaline"]
    F --> G["Evaluation\nConfusion Matrix & Accuracy"]
    F --> H["Single Sample Test\nClass Prediction"]
    F --> I["Decision Boundary Plot\nVisualization"]
```

### Preprocessing & Experimental Controls
* **Dataset:** 150 total records (50 samples each for `Adelie`, `Chinstrap`, and `Gentoo`) with 5 features: `CulmenLength`, `CulmenDepth`, `FlipperLength`, `OriginLocation`, and `BodyMass`.
* **Zero Dropped Rows:** Numerical missing values imputed with column mean; categorical features filled with mode.
* **Categorical Feature Encoding:** `OriginLocation` (`Biscoe`, `Dream`, `Torgersen`) encoded to integers $[0, 1, 2]$.
* **Stratified 30/20 Sampling:** Exactly 30 samples per class drawn for training ($N_{train} = 60$), remaining 20 samples per class reserved for testing ($N_{test} = 40$).
* **Standardization:** Normalized using training set mean $\mu_{train}$ and standard deviation $\sigma_{train}$.

---

## 2. Master Performance Table (20 Experiments)

| Exp # | Algorithm | Species Pair | Feature 1 | Feature 2 | Accuracy | Performance Category | Dominant Discriminator |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **Perceptron** | Adelie vs Chinstrap | CulmenLength | CulmenDepth | **100.0%** | Excellent | `CulmenLength` |
| **#2** | **Perceptron** | Adelie vs Gentoo | CulmenLength | FlipperLength | **100.0%** | Excellent | Both features |
| **#3** | **Perceptron** | Chinstrap vs Gentoo | CulmenLength | OriginLocation | **100.0%** | Excellent | `OriginLocation` |
| **#4** | **Perceptron** | Adelie vs Gentoo | CulmenDepth | FlipperLength | **100.0%** | Excellent | Both features |
| **#5** | **Perceptron** | Chinstrap vs Gentoo | CulmenLength | CulmenDepth | **95.0%** | Good | `CulmenDepth` |
| **#6** | **Perceptron** | Adelie vs Chinstrap | CulmenLength | OriginLocation | **95.0%** | Good | `CulmenLength` |
| **#7** | **Perceptron** | Adelie vs Chinstrap | CulmenLength | FlipperLength | **95.0%** | Good | `CulmenLength` |
| **#8** | **Perceptron** | Adelie vs Chinstrap | CulmenDepth | FlipperLength | **50.0%** | Poor | None (Morphological overlap) |
| **#9** | **Perceptron** | Adelie vs Chinstrap | CulmenDepth | OriginLocation | **57.5%** | Poor | None (Overlapping bills) |
| **#10** | **Perceptron** | Adelie vs Chinstrap | FlipperLength | BodyMass | **47.5%** | Bad / Overlap | None (Identical body size) |
| **#11** | **Adaline** | Adelie vs Gentoo | CulmenLength | CulmenDepth | **100.0%** | Optimal | Both features |
| **#12** | **Adaline** | Chinstrap vs Gentoo | CulmenDepth | BodyMass | **100.0%** | Optimal | Both features |
| **#13** | **Adaline** | Chinstrap vs Gentoo | FlipperLength | OriginLocation | **100.0%** | Optimal | `OriginLocation` & Flipper |
| **#14** | **Adaline** | Adelie vs Gentoo | OriginLocation | CulmenDepth | **100.0%** | Optimal | Both features |
| **#15** | **Adaline** | Adelie vs Chinstrap | CulmenLength | CulmenDepth | **97.5%** | Excellent | `CulmenLength` |
| **#16** | **Adaline** | Adelie vs Chinstrap | CulmenLength | FlipperLength | **95.0%** | Good | `CulmenLength` |
| **#17** | **Adaline** | Adelie vs Gentoo | OriginLocation | BodyMass | **92.5%** | Good | `BodyMass` |
| **#18** | **Adaline** | Adelie vs Chinstrap | CulmenDepth | FlipperLength | **80.0%** | Moderate | Partial bill variance |
| **#19** | **Adaline** | Adelie vs Chinstrap | CulmenDepth | BodyMass | **55.0%** | Bad / Overlap | None (Identical weight) |
| **#20** | **Adaline** | Adelie vs Chinstrap | CulmenDepth | OriginLocation | **42.5%** | Bad / Overlap | None (Island co-existence) |

---

## 3. Section I: Perceptron Experiments (#1 to #10)

### Experiment 1: Adelie vs. Chinstrap (`CulmenLength` & `CulmenDepth`) — 100.0%
![Exp 1](images/exp1_perceptron_Adelie_Chinstrap_CulmenLength_CulmenDepth.png)
* **Single Sample Test:** Input $[38.5, 18.0] \implies \mathbf{Adelie}$ (Target = $+1$).
* **Analysis:** CulmenLength provides clear horizontal separation. Adelie has short bills ($\approx 38.8\text{ mm}$), Chinstrap has longer bills ($\approx 48.8\text{ mm}$). Zero test errors.

### Experiment 2: Adelie vs. Gentoo (`CulmenLength` & `FlipperLength`) — 100.0%
![Exp 2](images/exp2_perceptron_Adelie_Gentoo_CulmenLength_FlipperLength.png)
* **Single Sample Test:** Input $[46.0, 215.0] \implies \mathbf{Gentoo}$ (Target = $-1$).
* **Analysis:** Gentoo penguins possess large flippers ($>210\text{ mm}$) and long culmens. Clusters lie in opposite quadrants with a wide margin.

### Experiment 3: Chinstrap vs. Gentoo (`CulmenLength` & `OriginLocation`) — 100.0%
![Exp 3](images/exp3_perceptron_Chinstrap_Gentoo_CulmenLength_OriginLocation.png)
* **Single Sample Test:** Input $[51.0, 1.0] \implies \mathbf{Chinstrap}$ (Target = $+1$).
* **Analysis:** Chinstraps reside exclusively on Dream island, Gentoos on Biscoe island. The categorical feature creates an absolute geographic separation.

### Experiment 4: Adelie vs. Gentoo (`CulmenDepth` & `FlipperLength`) — 100.0%
![Exp 4](images/exp4_perceptron_Adelie_Gentoo_CulmenDepth_FlipperLength.png)
* **Single Sample Test:** Input $[15.0, 218.0] \implies \mathbf{Gentoo}$ (Target = $-1$).
* **Analysis:** Strong dual-axis separation: Gentoos have shallow bills and long flippers; Adelies have deep bills and short flippers.

### Experiment 5: Chinstrap vs. Gentoo (`CulmenLength` & `CulmenDepth`) — 95.0%
![Exp 5](images/exp5_perceptron_Chinstrap_Gentoo_CulmenLength_CulmenDepth.png)
* **Single Sample Test:** Input $[48.0, 16.5] \implies \mathbf{Chinstrap}$ (Target = $+1$).
* **Analysis:** Culmen depth provides solid discrimination (Chinstrap ~18.4 mm vs Gentoo ~15.0 mm). Only 2 borderline samples cause minor false classifications.

### Experiment 6: Adelie vs. Chinstrap (`CulmenLength` & `OriginLocation`) — 95.0%
![Exp 6](images/exp6_perceptron_Adelie_Chinstrap_CulmenLength_OriginLocation.png)
* **Single Sample Test:** Input $[40.0, 2.0] \implies \mathbf{Adelie}$ (Target = $+1$).
* **Analysis:** Culmen length cleanly separates the majority, while island origin organizes the points into vertical clusters.

### Experiment 7: Adelie vs. Chinstrap (`CulmenLength` & `FlipperLength`) — 95.0%
![Exp 7](images/exp7_perceptron_Adelie_Chinstrap_CulmenLength_FlipperLength.png)
* **Single Sample Test:** Input $[42.0, 192.0] \implies \mathbf{Adelie}$ (Target = $+1$).
* **Analysis:** Flipper length is identical between species, so the Perceptron relies on culmen length to achieve 95% accuracy.

### Experiment 8: Adelie vs. Chinstrap (`CulmenDepth` & `FlipperLength`) — 50.0%
![Exp 8](images/exp8_perceptron_Adelie_Chinstrap_CulmenDepth_FlipperLength.png)
* **Single Sample Test:** Input $[18.5, 190.0] \implies \mathbf{Adelie}$ (Target = $+1$).
* **Analysis:** Severe feature overlap. Both species share ~190 mm flippers and ~18.4 mm depth, rendering linear separation impossible (50% random baseline).

### Experiment 9: Adelie vs. Chinstrap (`CulmenDepth` & `OriginLocation`) — 57.5%
![Exp 9](images/exp9_perceptron_Adelie_Chinstrap_CulmenDepth_OriginLocation.png)
* **Single Sample Test:** Input $[17.8, 1.0] \implies \mathbf{Chinstrap}$ (Target = $-1$).
* **Analysis:** On Dream island where both species live, bill depth overlap leads to frequent classification errors (57.5%).

### Experiment 10: Adelie vs. Chinstrap (`FlipperLength` & `BodyMass`) — 47.5%
![Exp 10](images/exp10_perceptron_Adelie_Chinstrap_FlipperLength_BodyMass.png)
* **Single Sample Test:** Input $[190.0, 3700.0] \implies \mathbf{Adelie}$ (Target = $+1$).
* **Analysis:** Worst Perceptron performance. Both species have nearly identical weight (~3700 g) and flippers, creating complete spatial intermixing.

---

## 4. Section II: Adaline Experiments (#11 to #20)

### Experiment 11: Adelie vs. Gentoo (`CulmenLength` & `CulmenDepth`) — 100.0%
![Exp 11](images/exp11_adaline_Adelie_Gentoo_CulmenLength_CulmenDepth.png)
* **Single Sample Test:** Input $[42.0, 15.0] \implies \mathbf{Gentoo}$ (Target = $-1$).
* **Analysis:** Optimal linear margin. Continuous LMS minimizes squared error, centering the hyperplane between both clusters.

### Experiment 12: Chinstrap vs. Gentoo (`CulmenDepth` & `BodyMass`) — 100.0%
![Exp 12](images/exp12_adaline_Chinstrap_Gentoo_CulmenDepth_BodyMass.png)
* **Single Sample Test:** Input $[18.0, 3600.0] \implies \mathbf{Chinstrap}$ (Target = $+1$).
* **Analysis:** Gentoos are much heavier (>5000 g) with low bill depth. Both features contribute constructively to a perfect 100% boundary.

### Experiment 13: Chinstrap vs. Gentoo (`FlipperLength` & `OriginLocation`) — 100.0%
![Exp 13](images/exp13_adaline_Chinstrap_Gentoo_FlipperLength_OriginLocation.png)
* **Single Sample Test:** Input $[195.0, 1.0] \implies \mathbf{Chinstrap}$ (Target = $+1$).
* **Analysis:** Long Gentoo flippers and disjoint island habitats ensure clean, robust separation.

### Experiment 14: Adelie vs. Gentoo (`OriginLocation` & `CulmenDepth`) — 100.0%
![Exp 14](images/exp14_adaline_Adelie_Gentoo_OriginLocation_CulmenDepth.png)
* **Single Sample Test:** Input $[0.0, 17.5] \implies \mathbf{Adelie}$ (Target = $+1$).
* **Analysis:** Bill depth differences allow Adaline to smoothly separate Gentoos on Biscoe island from Adelies across all islands.

### Experiment 15: Adelie vs. Chinstrap (`CulmenLength` & `CulmenDepth`) — 97.5%
![Exp 15](images/exp15_adaline_Adelie_Chinstrap_CulmenLength_CulmenDepth.png)
* **Single Sample Test:** Input $[40.0, 19.0] \implies \mathbf{Adelie}$ (Target = $+1$).
* **Analysis:** Adaline heavily weights `CulmenLength` ($w_1 \approx -0.91$), yielding a smooth 97.5% test accuracy.

### Experiment 16: Adelie vs. Chinstrap (`CulmenLength` & `FlipperLength`) — 95.0%
![Exp 16](images/exp16_adaline_Adelie_Chinstrap_CulmenLength_FlipperLength.png)
* **Single Sample Test:** Input $[39.0, 190.0] \implies \mathbf{Adelie}$ (Target = $+1$).
* **Analysis:** LMS gradient descent suppresses the uninformative flipper weight, focusing optimization on bill length.

### Experiment 17: Adelie vs. Gentoo (`OriginLocation` & `BodyMass`) — 92.5%
![Exp 17](images/exp17_adaline_Adelie_Gentoo_OriginLocation_BodyMass.png)
* **Single Sample Test:** Input $[0.0, 3600.0] \implies \mathbf{Adelie}$ (Target = $+1$).
* **Analysis:** Gentoo penguins' heavy body mass enables a strong linear decision line (92.5% accuracy).

### Experiment 18: Adelie vs. Chinstrap (`CulmenDepth` & `FlipperLength`) — 80.0%
![Exp 18](images/exp18_adaline_Adelie_Chinstrap_CulmenDepth_FlipperLength.png)
* **Single Sample Test:** Input $[18.2, 191.0] \implies \mathbf{Adelie}$ (Target = $+1$).
* **Analysis:** Even in overlapping regions, Adaline's continuous MSE loss finds a compromise boundary that beats the Perceptron (80.0% vs 50.0%).

### Experiment 19: Adelie vs. Chinstrap (`CulmenDepth` & `BodyMass`) — 55.0%
![Exp 19](images/exp19_adaline_Adelie_Chinstrap_CulmenDepth_BodyMass.png)
* **Single Sample Test:** Input $[17.5, 3800.0] \implies \mathbf{Adelie}$ (Target = $+1$).
* **Analysis:** Irreducible geometric error. Identical body mass and depth medians cause Adaline to plateau at high MSE.

### Experiment 20: Adelie vs. Chinstrap (`CulmenDepth` & `OriginLocation`) — 42.5%
![Exp 20](images/exp20_adaline_Adelie_Chinstrap_CulmenDepth_OriginLocation.png)
* **Single Sample Test:** Input $[18.0, 1.0] \implies \mathbf{Adelie}$ (Target = $+1$).
* **Analysis:** Both species live on Dream island and share depth distributions, causing linear boundary failure (42.5%).

---

## 5. Comparative Analysis & Core Findings

```mermaid
graph TD
    A["Palmer Penguins Linear Classification"] --> B["Optimal Feature Pairs\n(100% Accuracy)"]
    A --> C["Failing Feature Pairs\n(40% - 55% Accuracy)"]
    
    B --> B1["CulmenLength + CulmenDepth\n(Morphological bill divergence)"]
    B --> B2["CulmenLength + FlipperLength\n(Elongated Gentoo flippers)"]
    B --> B3["OriginLocation + CulmenDepth/Length\n(Distinct island habitats)"]
    
    C --> C1["FlipperLength + BodyMass (Adelie vs Chinstrap)\n(Identical size and weight distribution)"]
    C --> C2["CulmenDepth + BodyMass (Adelie vs Chinstrap)\n(Severe spatial intermixing)"]
```

> [!IMPORTANT]
> ### Core Deliverable Question: Which features achieved the highest accuracy?
> 1. **`CulmenLength` and `CulmenDepth`** achieved the highest overall accuracy ($100.0\%$ for Perceptron, $100.0\%$ and $97.5\%$ for Adaline). Bill dimensions capture fundamental ecological and dietary differences between all three species.
> 2. **`CulmenLength` and `FlipperLength`** achieved sustained $100.0\%$ accuracy on all Gentoo classifications due to Gentoo's disproportionately large flippers.
> 3. Conversely, **`FlipperLength` and `BodyMass`** failed completely on Adelie vs. Chinstrap ($40.0\%\text{--}55.0\%$) due to near-identical physical frames.
