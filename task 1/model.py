import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load the Data
def load_data(file_path, selected_features=['CulmenLength', 'CulmenDepth'], class1='Adelie', class2='Chinstrap', return_scaling=False):
    df = pd.read_csv(file_path)

    for col in df.columns:
        if df[col].dtype in [float, int]:
            df[col] = df[col].fillna(df[col].mean())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

    for col in selected_features:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.Categorical(df[col]).codes
    
    class_column = 'Species'
    
    df_filtered = df[df[class_column].isin([class1, class2])].copy()
    df_filtered['target'] = np.where(df_filtered[class_column] == class1, 1, -1)

    train_chunks = []
    test_chunks = []
    for cls in [class1, class2]:
        class_data = df_filtered[df_filtered[class_column] == cls]
        shuffled = class_data.sample(frac=1, random_state=42).reset_index(drop=True)

        train_chunks.append(shuffled.iloc[:30])
        test_chunks.append(shuffled.iloc[30:50])

    train_df = pd.concat(train_chunks).sample(frac=1, random_state=42)
    test_df = pd.concat(test_chunks).sample(frac=1, random_state=42)
    
    X_train = train_df[selected_features].values
    y_train = train_df['target'].values
    X_test = test_df[selected_features].values
    y_test = test_df['target'].values

    # feature scaling
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0 #prevent division by zero

    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    if return_scaling:
        return X_train, y_train, X_test, y_test, mean, std
    return X_train, y_train, X_test, y_test



class Perceptron:
    def __init__(self, learning_rate=0.01, epochs=50, use_bias=True):
        self.lr = learning_rate
        self.epochs = epochs
        self.use_bias = use_bias
        self.weights = None
        self.bias = 0

    def signum(self, v):
        if v >= 0:
            return 1
        else:
            return -1
    
    def fit(self, X, y):
        n_samples, n_features = X.shape

        self.weights = np.random.rand(n_features) * 0.01
        self.bias = np.random.rand() * 0.01 if self.use_bias else 0.0

        for epoch in range(self.epochs):
            errors_count = 0
            for xi, target in zip(X, y):
                # v = W^T * x + b
                v = np.dot(self.weights, xi) + self.bias
                output = self.signum(v)
                error = target - output

                if error != 0:
                    self.weights += self.lr * error * xi

                    if self.use_bias:
                        self.bias += self.lr * error
                    errors_count += 1

            if errors_count == 0:
                break


    def predict(self, X):
        predictions = []
        for xi in X:
            v = np.dot(self.weights, xi) + self.bias
            predictions.append(self.signum(v))

        return np.array(predictions)


# Adaline
class Adaline:
    def __init__(self, learning_rate, mse_threshold, epochs, use_bias=True):
        self.lr = learning_rate
        self.mse_threshold = mse_threshold
        self.epochs = epochs
        self.use_bias = use_bias
        self.weights = None
        self.bias = 0.0

    def fit(self, X, y):
        n_samples, n_features = X.shape

        self.weights = np.random.rand(n_features) * 0.01
        self.bias = np.random.rand() * 0.01 if self.use_bias else 0.0

        for epoch in range(self.epochs):
            for xi, target in zip(X, y):
                net_input = np.dot(self.weights, xi) + self.bias
                output = net_input # Linear activation function
                error = target - output

                self.weights += self.lr * error * xi
                if self.use_bias:
                    self.bias += self.lr * error

            # Calculate MSE at the end of the epoch
            all_outputs = np.dot(X, self.weights) + self.bias
            errors = y - all_outputs
            mse = np.mean(errors**2)
            if mse < self.mse_threshold:
                break

    def predict(self, X):
        net_input = np.dot(X, self.weights) + self.bias

        return np.where(net_input >= 0.0, 1, -1)



def confusion_matrix(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == -1) & (y_pred == -1))
    fp = np.sum((y_true == -1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == -1))

    return np.array([[tp, fn], [fp, tn]])

def plot_boundary(X, y, weights, bias, feature_names, class1_name, class2_name, title):
  plt.figure(figsize=(7, 5))
  plt.scatter(X[y == 1, 0], X[y == 1, 1], color='blue', label=class1_name)
  plt.scatter(X[y == -1, 0], X[y == -1, 1], color='orange', label=class2_name)

  x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
  x1_vals = np.linspace(x1_min, x1_max, 100)

  if len(weights) >= 2:
    if weights[1] != 0:
      x2_vals = (-weights[0] * x1_vals - bias) / weights[1]
      plt.plot(
          x1_vals, x2_vals, color='green', linewidth=2, label='Decision Line'
      )
    elif weights[0] != 0:
      plt.axvline(x=-bias / weights[0], color='green', linewidth=2, label='Decision Line')

  plt.ylim(X[:, 1].min() - 1, X[:, 1].max() + 1)
  plt.xlabel(f'{feature_names[0]} (Scaled)')
  plt.ylabel(f'{feature_names[1]} (Scaled)')
  plt.title(title)
  plt.legend()
  plt.grid(True)
  plt.show()
