import numpy as np
import pandas as pd


def load_data(file_path, features=None, classes=None, return_scaling=True,):
    if features is None:
        features = ['CulmenLength', 'CulmenDepth', 'FlipperLength', 'OriginLocation', 'BodyMass']

    if classes is None:
        classes = ['Adelie', 'Chinstrap', 'Gentoo']

    
    df = pd.read_csv(file_path)

    # fill missing values
    for col in df.columns:
        if df[col].dtype in [float, int]:
            df[col] = df[col].fillna(df[col].mean())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

    # categorical encoding
    for col in features:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.Categorical(df[col]).codes

    class_column = 'Species'
    df_filtered = df[df[class_column].isin(classes)].copy()

    # integer encoding for classes
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    df_filtered['label'] = df_filtered[class_column].map(class_to_idx)

    train_chunks = []
    test_chunks = []

    # 30 training samples, 20 testing
    for cls in classes:
        class_data = df_filtered[df_filtered[class_column] == cls]
        shuffled = class_data.sample(frac=1, random_state=42).reset_index(drop=True)

        train_chunks.append(shuffled.iloc[:30])
        test_chunks.append(shuffled.iloc[30:50])

    train_df = pd.concat(train_chunks).sample(frac=1, random_state=42)
    test_df = pd.concat(test_chunks).sample(frac=1, random_state=42)

    X_train = train_df[features].values
    y_train = train_df['label'].values
    X_test = test_df[features].values
    y_test = test_df['label'].values

    # normalization
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0  # avoid dividing by 0

    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    # One-Hot Encoding for Output Layer
    Y_train_onehot = np.zeros((len(y_train), len(classes)))
    for i, label in enumerate(y_train):
        Y_train_onehot[i, label] = 1.0

    if return_scaling:
        return X_train, Y_train_onehot, y_train, X_test, y_test, mean, std
    
    return X_train, Y_train_onehot, y_train, X_test, y_test


class MultiLayerPerceptron:
    def __init__(
      self,
      input_dim=5,
      hidden_layers_nodes=None,
      output_dim=3,
      lr=0.01,
      epochs=100,
      use_bias=True,
      activation='Sigmoid',
      ):
        self.lr = lr
        self.epochs = epochs
        self.use_bias = use_bias
        self.activation_name = activation
        if hidden_layers_nodes is None:
            hidden_layers_nodes = [4, 4]

        # Define architecture: [input_dim, hidden_layers, output_dim]
        self.layer_sizes = [input_dim] + hidden_layers_nodes + [output_dim]
        self.num_layers = len(self.layer_sizes)

        self.weights = []
        self.biases = []
        for i in range(self.num_layers - 1):
            w = np.random.randn(self.layer_sizes[i], self.layer_sizes[i + 1]) * 0.1
            b = (np.random.randn(1, self.layer_sizes[i + 1]) * 0.1 if self.use_bias
                 else np.zeros((1, self.layer_sizes[i + 1])))
            
            self.weights.append(w)
            self.biases.append(b)

    def _activation(self, x):
        if self.activation_name == 'Sigmoid':
            return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500))) # Overflow Protection
        elif self.activation_name in ['tanh', 'Hyperbolic Tangent']:
            return np.tanh(x)
        else:
            raise ValueError(f"Unsupported activation: {self.activation_name}")

    def _activation_derivative(self, phi):
        if self.activation_name == 'Sigmoid':
            return phi * (1.0 - phi)
        elif self.activation_name in ['tanh', 'Hyperbolic Tangent']:
            return 1.0 - phi**2
        else:
            raise ValueError(f"Unsupported activation: {self.activation_name}")

    def forward(self, x):
        activations = [x.reshape(1, -1)]
        z = []

        for i in range(len(self.weights)):
            v = (np.dot(activations[-1], self.weights[i]) + (self.biases[i] if self.use_bias else 0))
            z.append(v)

            y = self._activation(v)
            activations.append(y)

        
        return z, activations # activations is phi(z)

    def backward(self, activations, y_target):

        y_target = np.asarray(y_target).reshape(1, -1) # (1, output_dim)

        deltas = [None] * (self.num_layers - 1)

        # output layer error
        y_out = activations[-1]
        error_out = y_target - y_out
        deltas[-1] = error_out * self._activation_derivative(y_out)

        # hidden layers error
        for i in range(self.num_layers - 3, -1, -1):
            error_h = np.dot(deltas[i + 1], self.weights[i + 1].T)
            deltas[i] = error_h * self._activation_derivative(activations[i + 1])

        # update the wights
        for i in range(len(self.weights)):
            self.weights[i] += self.lr * np.dot(activations[i].T, deltas[i])

            if self.use_bias:
                self.biases[i] += self.lr * deltas[i]

    def fit(self, X, y):
        n_samples = X.shape[0]

        for epoch in range(self.epochs):
            indices = np.random.permutation(n_samples)

            for idx in indices:
                x = X[idx]
                target = y[idx].reshape(1, -1)

                if self.activation_name in ['tanh', 'Hyperbolic Tangent']:
                    target = np.where(target == 0, -1.0, 1.0)

                _, activations = self.forward(x)
                self.backward(activations, target)

    def predict(self, X):
        predictions = []

        for x in X:
            _, activations = self.forward(x)
            out = activations[-1][0]
            predictions.append(np.argmax(out))
        
        return np.array(predictions)

def multi_class_confusion_matrix(y_true, y_pred, num_classes=3):
  cm = np.zeros((num_classes, num_classes), dtype=int)
  for t, p in zip(y_true, y_pred):
    cm[t, p] += 1
  return cm