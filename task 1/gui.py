import tkinter as tk
from tkinter import messagebox, ttk
import matplotlib.pyplot as plt
import numpy as np


from model import (Adaline, Perceptron, confusion_matrix, load_data, plot_boundary)
class ClassifierGUI:
    def __init__(self, root):
        self.root = root
        self.root.title('Lab 3 - Perceptron & Adaline Classifier')
        self.root.geometry('550x650')

        self.features_list = ['CulmenLength', 'CulmenDepth', 'FlipperLength', 'OriginLocation', 'BodyMass']
        self.classes_list = ['Adelie', 'Chinstrap', 'Gentoo']

        self.create_widgets()

    def create_widgets(self):
        title = tk.Label(self.root, text='Penguin Classification', font=('Arial', 14, 'bold'))
        title.pack(pady=10)

        frame = tk.Frame(self.root)
        frame.pack(pady=10, padx=20, fill='x')

        # Feature 1 Selection
        tk.Label(frame, text='Feature 1:').grid( row=0, column=0, sticky='w', pady=5)
        self.feat1_cb = ttk.Combobox(frame, values=self.features_list, state='readonly', width=20)
        self.feat1_cb.grid(row=0, column=1, pady=5)
        self.feat1_cb.set(self.features_list[0])

        # Feature 2 Selection
        tk.Label(frame, text='Feature 2:').grid(row=1, column=0, sticky='w', pady=5)
        self.feat2_cb = ttk.Combobox(frame, values=self.features_list, state='readonly', width=20)
        self.feat2_cb.grid(row=1, column=1, pady=5)
        self.feat2_cb.set(self.features_list[1])


        # Class 1 Selection
        tk.Label(frame, text='Class 1 (Target = 1):').grid(row=2, column=0, sticky='w', pady=5)
        self.class1_cb = ttk.Combobox(frame, values=self.classes_list, state='readonly', width=20)
        self.class1_cb.grid(row=2, column=1, pady=5)
        self.class1_cb.set(self.classes_list[0])

        # Class 2 Selection
        tk.Label(frame, text='Class 2 (Target = -1):').grid(row=3, column=0, sticky='w', pady=5)
        self.class2_cb = ttk.Combobox(frame, values=self.classes_list, state='readonly', width=20)
        self.class2_cb.grid(row=3, column=1, pady=5)
        self.class2_cb.set(self.classes_list[1])


        # Algorithm Choice
        tk.Label(frame, text='Algorithm:').grid(row=4, column=0, sticky='w', pady=5)
        self.algo_var = tk.StringVar(value='Perceptron')
        tk.Radiobutton(frame, text='Perceptron', variable=self.algo_var, value='Perceptron').grid(row=4, column=1, sticky='w')
        tk.Radiobutton(frame, text='Adaline', variable=self.algo_var, value='Adaline').grid(row=5, column=1, sticky='w')

        # Hyperparameters
        tk.Label(frame, text='Learning Rate (eta):').grid(row=6, column=0, sticky='w', pady=5)
        self.lr_entry = tk.Entry(frame, width=22)
        self.lr_entry.grid(row=6, column=1, pady=5)
        self.lr_entry.insert(0, '0.01')

        tk.Label(frame, text='Epochs (m):').grid(row=7, column=0, sticky='w', pady=5)
        self.epochs_entry = tk.Entry(frame, width=22)
        self.epochs_entry.grid(row=7, column=1, pady=5)
        self.epochs_entry.insert(0, '50')

        tk.Label(frame, text='MSE Threshold (Adaline):').grid(row=8, column=0, sticky='w', pady=5)
        self.mse_entry = tk.Entry(frame, width=22)
        self.mse_entry.grid(row=8, column=1, pady=5)
        self.mse_entry.insert(0, '0.00001')

        # Bias Checkbox
        self.bias_var = tk.BooleanVar(value=True)
        tk.Checkbutton(frame, text='Use Bias', variable=self.bias_var).grid(row=9, column=0, columnspan=2, pady=5)

        # Run Button
        run_btn = tk.Button(self.root, text='Train & Evaluate', bg='green', fg='white', font=('Arial', 11, 'bold'), command=self.run_model)
        run_btn.pack(pady=10)

        # Results Text Box
        self.result_text = tk.Text(self.root, height=10, width=60)
        self.result_text.pack(pady=10)


    def run_model(self):
        try:
            f1 = self.feat1_cb.get()
            f2 = self.feat2_cb.get()
            if f1 == f2:
                messagebox.showerror('Error', 'Please select two different features!')
                return


            c1 = self.class1_cb.get()
            c2 = self.class2_cb.get()
            if c1 == c2:
                messagebox.showerror('Error', 'Please select two different classes!')
                return
            lr = float(self.lr_entry.get())
            epochs = int(self.epochs_entry.get())
            mse_thresh = float(self.mse_entry.get())
            use_bias = self.bias_var.get()
            algo = self.algo_var.get()

            selected_features = [f1, f2]

            X_train, y_train, X_test, y_test = load_data('penguins.csv', selected_features, c1, c2)

            # training the model
            if algo == 'Perceptron':
                model = Perceptron(learning_rate=lr, epochs=epochs, use_bias=use_bias)
                model.fit(X_train, y_train)
            else:
                model = Adaline(learning_rate=lr, mse_threshold=mse_thresh, epochs=epochs, use_bias=use_bias)
                model.fit(X_train, y_train)

            # Predict & Evaluate
            y_pred = model.predict(X_test)
            cm = confusion_matrix(y_test, y_pred)
            accuracy = (cm[0, 0] + cm[1, 1]) / np.sum(cm) * 100

            # Display results
            self.result_text.delete('1.0', tk.END)
            self.result_text.insert(tk.END, f'=== Algorithm: {algo} ===\n')
            self.result_text.insert(tk.END, f'Features: {f1}, {f2} | Classes: {c1} vs {c2}\n')
            self.result_text.insert(tk.END, f'Confusion Matrix:\n{str(cm)}\n')
            self.result_text.insert(tk.END, f'Overall Accuracy: {accuracy:.2f}%\n')

            
            plot_boundary(X_test, y_test, model.weights, model.bias, selected_features, c1, c2, f'{algo} Decision Boundary')
        except Exception as e:
            messagebox.showerror('Error', str(e))



if __name__ == '__main__':
  root = tk.Tk()
  app = ClassifierGUI(root)
  root.mainloop()