import os
import tkinter as tk
from tkinter import messagebox, ttk
from model import MultiLayerPerceptron, load_data, multi_class_confusion_matrix
import numpy as np


class MLPGUI:

  def __init__(self, root):
    self.root = root
    self.root.title('MLP Backpropagation Classifier')
    self.root.geometry('640x880')

    self.features_list = ['CulmenLength', 'CulmenDepth', 'FlipperLength', 'OriginLocation', 'BodyMass']
    self.classes_list = ['Adelie', 'Chinstrap', 'Gentoo']

    self.model = None
    self.mean = None
    self.std = None
    self.hidden_entries = []

    self.create_widgets()

  def create_widgets(self):
    title = tk.Label(self.root, text='MLP Backpropagation Classifier',font=('Arial', 14, 'bold'))
    title.pack(pady=10)

    # 1. Hyperparameter & Architecture Configuration Frame
    config_frame = tk.LabelFrame(self.root, text='Network Architecture & Parameters',font=('Arial', 10, 'bold'))
    config_frame.pack(pady=5, padx=20, fill='x')

    # Number of Hidden Layers
    tk.Label(config_frame, text='Number of Hidden Layers:').grid(row=0, column=0, sticky='w', pady=5, padx=5)
    self.num_layers_entry = tk.Entry(config_frame, width=15)
    self.num_layers_entry.grid(row=0, column=1, pady=5, padx=5)
    self.num_layers_entry.insert(0, '2')

    set_layers_btn = tk.Button(config_frame, text='Set Neurons', command=self.generate_neuron_fields)
    set_layers_btn.grid(row=0, column=2, padx=5, pady=5)

    # Dynamic Frame for Hidden Layers Neurons
    self.neurons_frame = tk.Frame(config_frame)
    self.neurons_frame.grid(row=1, column=0, columnspan=3, sticky='w', pady=5, padx=5)
    self.generate_neuron_fields()

    # Learning Rate
    tk.Label(config_frame, text='Learning Rate:').grid(row=2, column=0, sticky='w', pady=5, padx=5)
    self.lr_entry = tk.Entry(config_frame, width=20)
    self.lr_entry.grid(row=2, column=1, pady=5, padx=5)
    self.lr_entry.insert(0, '0.01')

    # Epochs
    tk.Label(config_frame, text='Number of Epochs:').grid(row=3, column=0, sticky='w', pady=5, padx=5)
    self.epochs_entry = tk.Entry(config_frame, width=20)
    self.epochs_entry.grid(row=3, column=1, pady=5, padx=5)
    self.epochs_entry.insert(0, '100')

    # Activation Function Choice
    tk.Label(config_frame, text='Activation Function:').grid(row=4, column=0, sticky='w', pady=5, padx=5)
    self.act_var = tk.StringVar(value='Sigmoid')
    self.act_cb = ttk.Combobox(
        config_frame, 
        textvariable=self.act_var,
        values=['Sigmoid', 'Hyperbolic Tangent'],
        state='readonly',
        width=18,
    )
    self.act_cb.grid(row=4, column=1, pady=5, padx=5)

    # Bias Checkbox
    self.bias_var = tk.BooleanVar(value=True)
    tk.Checkbutton(
        config_frame, text='Add Bias', variable=self.bias_var
    ).grid(row=5, column=0, columnspan=2, sticky='w', padx=5, pady=5)

    # Train Button
    train_btn = tk.Button(
        self.root,
        text='Train & Evaluate MLP',
        bg='#28a745',
        fg='white',
        font=('Arial', 11, 'bold'),
        command=self.run_mlp,
    )
    train_btn.pack(pady=10)

    # 2. Results Output Text Area
    self.result_text = tk.Text(self.root, height=12, width=72)
    self.result_text.pack(pady=5)

    # 3. Single Sample Testing Frame (5 Features)
    sample_frame = tk.LabelFrame(self.root, text='Test Single Sample (5 Features)', font=('Arial', 10, 'bold'))
    sample_frame.pack(pady=10, padx=20, fill='x')

    self.sample_entries = {}
    for i, feat in enumerate(self.features_list):
      row = i // 2
      col = (i % 2) * 2
      tk.Label(sample_frame, text=f'{feat}:').grid(
          row=row, column=col, sticky='w', padx=5, pady=4
      )
      if feat == 'OriginLocation':
        entry = ttk.Combobox(sample_frame, values=['Biscoe', 'Dream', 'Torgersen'], state='readonly', width=10)
        entry.set('Biscoe')
      else:
        entry = tk.Entry(sample_frame, width=12)
      entry.grid(row=row, column=col + 1, padx=5, pady=4)
      self.sample_entries[feat] = entry

    classify_btn = tk.Button(
        sample_frame,
        text='Classify Sample',
        bg='#007acc',
        fg='white',
        font=('Arial', 9, 'bold'),
        command=self.classify_sample,
    )
    classify_btn.grid(row=3, column=0, columnspan=4, pady=8)

    self.sample_result_label = tk.Label(
        sample_frame,
        text='(Train the model first to classify a single sample)',
        font=('Arial', 9),
    )
    self.sample_result_label.grid(row=4, column=0, columnspan=4, pady=5)

  def generate_neuron_fields(self):
    """Dynamically generates input fields for neurons in each hidden layer."""
    for widget in self.neurons_frame.winfo_children():
      widget.destroy()

    try:
      num_hidden = int(self.num_layers_entry.get())
      if num_hidden < 1:
        num_hidden = 1
    except ValueError:
      num_hidden = 1

    self.hidden_entries = []
    for i in range(num_hidden):
      lbl = tk.Label(self.neurons_frame, text=f'Hidden Layer {i+1} Neurons:')
      lbl.grid(row=i, column=0, sticky='w', pady=2)
      entry = tk.Entry(self.neurons_frame, width=10)
      entry.grid(row=i, column=1, pady=2, padx=5)
      entry.insert(0, '4')
      self.hidden_entries.append(entry)

  def run_mlp(self):
    try:
      lr = float(self.lr_entry.get())
      epochs = int(self.epochs_entry.get())
      use_bias = self.bias_var.get()
      activation = self.act_var.get()

      hidden_layers = [int(e.get()) for e in self.hidden_entries]

      csv_path = os.path.join(os.path.dirname(__file__), 'penguins.csv')
      X_train, Y_train_onehot, y_train, X_test, y_test, mean, std = load_data(
          csv_path,
          features=self.features_list,
          classes=self.classes_list,
          return_scaling=True,
      )

      # Build and fit MLP model
      mlp = MultiLayerPerceptron(
          input_dim=len(self.features_list),
          hidden_layers_nodes=hidden_layers,
          output_dim=len(self.classes_list),
          lr=lr,
          epochs=epochs,
          use_bias=use_bias,
          activation=activation,
      )
      mlp.fit(X_train, Y_train_onehot)

      self.model = mlp
      self.mean = mean
      self.std = std

      # Evaluate Accuracy
      y_train_pred = mlp.predict(X_train)
      train_acc = np.mean(y_train_pred == y_train) * 100

      y_test_pred = mlp.predict(X_test)
      test_acc = np.mean(y_test_pred == y_test) * 100
      cm = multi_class_confusion_matrix(y_test, y_test_pred, num_classes=len(self.classes_list))

      # Render Output Results
      self.result_text.delete('1.0', tk.END)
      self.result_text.insert(tk.END, f'Backpropagation MLP\n')
      self.result_text.insert(tk.END, f'Activation Function: {activation}\n')
      self.result_text.insert(tk.END, f'Architecture: 5 -> {" -> ".join(map(str, hidden_layers))} -> 3\n')
      self.result_text.insert(tk.END, f'Hyperparameters: LR={lr}, Epochs={epochs}, Bias={use_bias}\n\n')
      self.result_text.insert(tk.END, f'Training Accuracy: {train_acc:.2f}%\n')
      self.result_text.insert(tk.END, f'Testing Accuracy:  {test_acc:.2f}%\n\n')
      self.result_text.insert(tk.END, f'Confusion Matrix (Rows=True Class, Cols=Predicted):\n{cm}\n')

    except Exception as e:
      messagebox.showerror('Error', str(e))

  def classify_sample(self):
    if self.model is None:
      messagebox.showerror('Error', 'Please train the MLP model first!')
      return

    try:
      origin_map = {'biscoe': 0.0, 'dream': 1.0, 'torgersen': 2.0}
      raw_vals = []
      for f in self.features_list:
        val_str = self.sample_entries[f].get().strip()
        if f == 'OriginLocation':
          val_lower = val_str.lower()
          if val_lower in origin_map:
            raw_vals.append(origin_map[val_lower])
          else:
            raw_vals.append(float(val_str))
        else:
          raw_vals.append(float(val_str))
      sample = np.array([raw_vals])
      sample_scaled = (sample - self.mean) / self.std

      pred_idx = self.model.predict(sample_scaled)[0]
      pred_class = self.classes_list[pred_idx]

      self.sample_result_label.config(
          text=f'Predicted Class: {pred_class} (Class ID: {pred_idx})',
          fg='green',
          font=('Arial', 10, 'bold'),
      )
    except ValueError:
      messagebox.showerror('Error', 'Please enter numerical values for all 5 features!')
    except Exception as e:
      messagebox.showerror('Error', str(e))


if __name__ == '__main__':
  root = tk.Tk()
  app = MLPGUI(root)
  root.mainloop()