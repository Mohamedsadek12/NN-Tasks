# Neural Networks Lab 4 - Task 2: Visualization & Analysis Report
**Multi-Layer Perceptron (MLP) Classifier with Backpropagation on Palmer Penguins Dataset**

> [!TIP]
> **Complete 13-Page PDF Report Generated:**
> The complete official PDF report containing all 10 experiment screenshots, dynamic architecture evaluations, and gradient analysis is available at:
> * **Deliverable PDF:** [`task 2/Task 2 Report.pdf`](file:///d:/University/Seventh%20Simester/Neural/Tasks/NN-Tasks/task%202/Task%202%20Report.pdf)
> * **Deliverable Word Doc:** [`task 2/Task 2 Report.docx`](file:///d:/University/Seventh%20Simester/Neural/Tasks/NN-Tasks/task%202/Task%202%20Report.docx)

---

## 1. Project Overview & Methodology

This report documents the implementation, experimental evaluation, and theoretical analysis of **Task 2 (Lab 4: Backpropagation Algorithm on Multi-Layer Neural Networks)**.

```mermaid
flowchart LR
    A["Raw Dataset\n(penguins.csv)"] --> B["Preprocess & Impute\n(Mean/Mode, No dropped rows)"]
    B --> C["5 Continuous & Categorical Features\n(OriginLocation Encoded)"]
    C --> D["Stratified Split\n30 Train / 20 Test per Class"]
    D --> E["Z-Score Standardization\nz = (x - μ_train) / σ_train"]
    E --> F["One-Hot Target Encoding\n[1,0,0], [0,1,0], [0,0,1]"]
    F --> G["MLP Forward Pass\nv = a*W + b, y = act(v)"]
    G --> H["MLP Backward Pass (Chain Rule)\nLocal gradients δ and weight updates"]
    H --> I["Evaluation & Single Sample Test\n3x3 Confusion Matrix & Accuracy"]
```

### Dataset & Preprocessing Pipeline
* **Dataset:** 150 instances (50 Adelie, 50 Chinstrap, 50 Gentoo).
* **Features Used:** All 5 attributes simultaneously: `CulmenLength`, `CulmenDepth`, `FlipperLength`, `OriginLocation`, and `BodyMass`.
* **Zero Dropped Rows:** Numerical missing values imputed with column mean; categorical missing values imputed with column mode.
* **Categorical Feature Encoding:** `OriginLocation` (`Biscoe`, `Dream`, `Torgersen`) mapped to $[0, 1, 2]$.
* **Stratified 30/20 Sampling:** Exactly 30 samples per species for training ($N_{train} = 90$), remaining 20 samples per species for testing ($N_{test} = 60$).
* **Standardization:** Normalized using training set statistics $\mu_{train}$ and $\sigma_{train}$.

---

## 2. Best Results Comparison Table (Lab 4 Slide 23 Requirement)

The table below summarizes the best performance achieved for each activation function along with the optimal hyperparameters:

| Activation Function | Train Accuracy | Test Accuracy | Learning Rate ($\eta$) | Epochs ($m$) | # Hidden Layers | # Hidden Nodes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sigmoid** | 98.89% | **98.33%** | 0.05 | 300 | 2 | 6, 4 |
| **Hyperbolic Tangent (Tanh)** | 100.00% | **100.00%** | 0.01 | 150 | 1 | 5 |

---

## 3. Case-by-Case Experimental Evaluation (10 Distinct Configurations)

---

### Case 1: Single Hidden Layer [4] with Sigmoid (98.33% Test Accuracy)
![Case 1](images/task2_exp1_sig_L1_N4.png)

* **Architecture:** $5 \to [4] \to 3$
* **Hyperparameters:** Learning Rate $\eta = 0.05$, Epochs $m = 200$, Add Bias = `True`
* **Performance:** Training Accuracy = **98.89%** | Testing Accuracy = **98.33%**
* **Confusion Matrix ($N = 60$):**
  $$\begin{pmatrix} 20 & 0 & 0 \\ 1 & 19 & 0 \\ 0 & 0 & 20 \end{pmatrix}$$
* **Analysis:** A minimal hidden layer of 4 neurons provides sufficient non-linear mapping capacity for Sigmoid. It achieves 98.33% test accuracy with only 1 Chinstrap sample misclassified as Adelie.

---

### Case 2: Two Hidden Layers [6, 4] with Sigmoid — Best Sigmoid (98.33% Test Accuracy)
![Case 2](images/task2_exp2_sig_L2_N6_4.png)

* **Architecture:** $5 \to [6, 4] \to 3$
* **Hyperparameters:** Learning Rate $\eta = 0.05$, Epochs $m = 300$, Add Bias = `True`
* **Performance:** Training Accuracy = **98.89%** | Testing Accuracy = **98.33%**
* **Confusion Matrix ($N = 60$):**
  $$\begin{pmatrix} 20 & 0 & 0 \\ 1 & 19 & 0 \\ 0 & 0 & 20 \end{pmatrix}$$
* **Analysis:** Two hidden layers allow the network to extract hierarchical feature interactions. With a slightly higher learning rate (0.05) and 300 epochs, gradients propagate effectively, establishing our top Sigmoid benchmark.

---

### Case 3: Three Hidden Layers [8, 6, 4] with Sigmoid — Vanishing Gradients (33.33%)
![Case 3](images/task2_exp3_sig_L3_N8_6_4.png)

* **Architecture:** $5 \to [8, 6, 4] \to 3$
* **Hyperparameters:** Learning Rate $\eta = 0.05$, Epochs $m = 400$, Add Bias = `True`
* **Performance:** Training Accuracy = **33.33%** | Testing Accuracy = **33.33%**
* **Confusion Matrix ($N = 60$):**
  $$\begin{pmatrix} 20 & 0 & 0 \\ 20 & 0 & 0 \\ 20 & 0 & 0 \end{pmatrix}$$
* **Analysis:** Demonstrates the classic **vanishing gradient problem**. The maximum derivative of Sigmoid is $\phi'(v) \le 0.25$. Chaining three hidden layers attenuates gradients by $(0.25)^3 \approx 0.0156$. Earlier layers receive near-zero updates, causing the network to collapse into predicting a single majority class (33.33% random baseline).

---

### Case 4: Single Hidden Layer [5] with Low LR (95.00% Test Accuracy)
![Case 4](images/task2_exp4_sig_L1_N5.png)

* **Architecture:** $5 \to [5] \to 3$
* **Hyperparameters:** Learning Rate $\eta = 0.01$, Epochs $m = 150$, Add Bias = `True`
* **Performance:** Training Accuracy = **94.44%** | Testing Accuracy = **95.00%**
* **Confusion Matrix ($N = 60$):**
  $$\begin{pmatrix} 20 & 0 & 0 \\ 3 & 17 & 0 \\ 0 & 0 & 20 \end{pmatrix}$$
* **Analysis:** With a smaller learning rate (0.01) and fewer epochs (150), Sigmoid updates conservatively, leaving 3 borderline Chinstrap samples misclassified due to slight underfitting.

---

### Case 5: Two Hidden Layers [4, 4] with Sigmoid without Bias (68.33% Test Accuracy)
![Case 5](images/task2_exp5_sig_L2_N4_4.png)

* **Architecture:** $5 \to [4, 4] \to 3$
* **Hyperparameters:** Learning Rate $\eta = 0.02$, Epochs $m = 250$, Add Bias = `False`
* **Performance:** Training Accuracy = **71.11%** | Testing Accuracy = **68.33%**
* **Confusion Matrix ($N = 60$):**
  $$\begin{pmatrix} 19 & 0 & 1 \\ 16 & 4 & 0 \\ 2 & 0 & 18 \end{pmatrix}$$
* **Analysis:** Removing the bias term forces all decision hyperplanes through the origin. Since Sigmoid outputs are strictly positive in $(0, 1)$, without bias to shift the activation thresholds, the model struggles severely (accuracy drops to 68.33%).

---

### Case 6: Single Hidden Layer [5] with Tanh — Overall Winner (100.00% Test Accuracy)
![Case 6](images/task2_exp6_hyp_L1_N5.png)

* **Architecture:** $5 \to [5] \to 3$
* **Hyperparameters:** Learning Rate $\eta = 0.01$, Epochs $m = 150$, Add Bias = `True`
* **Performance:** Training Accuracy = **100.00%** | Testing Accuracy = **100.00%**
* **Confusion Matrix ($N = 60$):**
  $$\begin{pmatrix} 20 & 0 & 0 \\ 0 & 20 & 0 \\ 0 & 0 & 20 \end{pmatrix}$$
* **Analysis:** Flawless performance. Hyperbolic Tangent is **zero-centered** ($-1$ to $+1$), which prevents systematic weight drift and allows balanced gradient descent. In only 150 epochs with $\eta = 0.01$, it achieves 100% accuracy on both training and test sets.

---

### Case 7: Two Hidden Layers [6, 4] with Tanh (98.33% Test Accuracy)
![Case 7](images/task2_exp7_hyp_L2_N6_4.png)

* **Architecture:** $5 \to [6, 4] \to 3$
* **Hyperparameters:** Learning Rate $\eta = 0.01$, Epochs $m = 200$, Add Bias = `True`
* **Performance:** Training Accuracy = **100.00%** | Testing Accuracy = **98.33%**
* **Confusion Matrix ($N = 60$):**
  $$\begin{pmatrix} 20 & 0 & 0 \\ 1 & 19 & 0 \\ 0 & 0 & 20 \end{pmatrix}$$
* **Analysis:** Two hidden layers achieve perfect training convergence and 98.33% test generalization, showing smooth boundary formation across all three classes.

---

### Case 8: Three Hidden Layers [8, 6, 4] with Tanh — Deep Network Success (100.00%)
![Case 8](images/task2_exp8_hyp_L3_N8_6_4.png)

* **Architecture:** $5 \to [8, 6, 4] \to 3$
* **Hyperparameters:** Learning Rate $\eta = 0.01$, Epochs $m = 250$, Add Bias = `True`
* **Performance:** Training Accuracy = **100.00%** | Testing Accuracy = **100.00%**
* **Confusion Matrix ($N = 60$):**
  $$\begin{pmatrix} 20 & 0 & 0 \\ 0 & 20 & 0 \\ 0 & 0 & 20 \end{pmatrix}$$
* **Analysis:** In contrast to Sigmoid which collapsed on 3 hidden layers (Case 3), Tanh's zero-centered gradients and higher maximum derivative (1.0 vs 0.25) enable seamless training through deep architectures, achieving 100.00% test accuracy.

---

### Case 9: Single Hidden Layer [4] with Small LR (98.33% Test Accuracy)
![Case 9](images/task2_exp9_hyp_L1_N4.png)

* **Architecture:** $5 \to [4] \to 3$
* **Hyperparameters:** Learning Rate $\eta = 0.005$, Epochs $m = 200$, Add Bias = `True`
* **Performance:** Training Accuracy = **100.00%** | Testing Accuracy = **98.33%**
* **Confusion Matrix ($N = 60$):**
  $$\begin{pmatrix} 20 & 0 & 0 \\ 1 & 19 & 0 \\ 0 & 0 & 20 \end{pmatrix}$$
* **Analysis:** Even with a conservative learning rate (0.005) and a small hidden layer of 4 neurons, Tanh demonstrates robust convergence.

---

### Case 10: Two Hidden Layers [6, 4] with Tanh without Bias (98.33% Test Accuracy)
![Case 10](images/task2_exp10_hyp_L2_N6_4.png)

* **Architecture:** $5 \to [6, 4] \to 3$
* **Hyperparameters:** Learning Rate $\eta = 0.01$, Epochs $m = 200$, Add Bias = `False`
* **Performance:** Training Accuracy = **100.00%** | Testing Accuracy = **98.33%**
* **Confusion Matrix ($N = 60$):**
  $$\begin{pmatrix} 20 & 0 & 0 \\ 1 & 19 & 0 \\ 0 & 0 & 20 \end{pmatrix}$$
* **Analysis:** Remarkably, Tanh maintains 98.33% accuracy even without bias. Because data standardization centers inputs around zero and Tanh outputs are centered at zero, hyperplanes passing through the origin can still partition symmetric clusters effectively.

---

## 4. In-Depth Comparative Analysis: Sigmoid vs. Tanh

```mermaid
graph TD
    A["Activation Functions in MLP"] --> B["Sigmoid: 1 / (1 + e^-v)"]
    A --> C["Hyperbolic Tangent: tanh(v)"]

    B --> B1["Range: (0, 1) -> Always Positive"]
    B --> B2["Derivative: phi * (1 - phi) <= 0.25"]
    B --> B3["Drawback: Vanishing gradients in deep layers"]
    B --> B4["Drawback: Severe dependency on Bias"]

    C --> C1["Range: (-1, +1) -> Zero-Centered"]
    C --> C2["Derivative: 1 - phi^2 <= 1.0"]
    C --> C3["Advantage: Fast backpropagation, no gradient collapse"]
    C --> C4["Advantage: Retains high accuracy even without Bias"]
```

1. **Zero-Centered Gradients:** Sigmoid outputs are strictly positive in $(0, 1)$, which restricts input gradients to be either all-positive or all-negative, causing inefficient zig-zag weight trajectories. Tanh outputs in $(-1, +1)$ provide symmetric updates that accelerate convergence.
2. **Gradient Saturation:** Sigmoid derivative reaches a maximum of only $0.25$, diminishing rapidly across successive layers. Tanh derivative peaks at $1.0$, allowing strong gradient flow through deep architectures.
3. **Accuracy Verdict:** **Hyperbolic Tangent (`tanh`)** is clearly superior for this classification task, achieving **100% accuracy** with fewer epochs and smaller network sizes.
