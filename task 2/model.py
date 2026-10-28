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

        self.layer_dcosts = [None] * (self.num_layers - 1)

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
            return 1.0 /(1.0 + np.exp(-np.clip(x, -500, 500))) # Overflow Protection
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
        net_values = []

        for i in range(len(self.weights)):
            v = (np.dot(activations[-1], self.weights[i])
            + (self.biases[i] if self.use_bias else 0))
            net_values.append(v)

            phi = self._activation(v)
            activations.append(phi)

        #net_values is z and activations is phi(z)
        return net_values, activations

    def backward(self, activations, y_target):
        # Compute dC/dz for output layer
        self.layer_dcosts[-1] = ((activations[-1] - y_target)
                                  * self._activation_derivative(activations[-1]))

        for i in range(self.num_layers - 3, -1, -1):
            self.layer_dcosts[i] = (
                np.dot(self.layer_dcosts[i + 1], self.weights[i + 1].T)
                * self._activation_derivative(activations[i + 1])
            )

        for i in range(len(self.weights)):
            self.weights[i] -= self.lr * np.dot(activations[i].T, self.layer_dcosts[i])

            if self.use_bias:
                self.biases[i] -= self.lr * self.layer_dcosts[i]

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim == 1:
            X = X.reshape(1, -1)
        if y.ndim == 1:
            y = y.reshape(1, -1) if X.shape[0] == 1 else y.reshape(-1, 1)

        if X.ndim != 2 or y.ndim != 2:
            raise ValueError("X and y must be one- or two-dimensional arrays")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must contain the same number of samples")
        if X.shape[1] != self.layer_sizes[0]:
            raise ValueError(
                f"X must have {self.layer_sizes[0]} features"
            )
        if y.shape[1] != self.layer_sizes[-1]:
            raise ValueError(
                f"y must have {self.layer_sizes[-1]} output values"
            )

        for _ in range(self.epochs):
            for xi, target in zip(X, y):
                _, activations = self.forward(xi)
                self.backward(activations, target.reshape(1, -1))

        return self
