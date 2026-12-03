import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('abalone.data', header=None)
df.columns = ['Sex', 'Length', 'Diameter', 'Height', 
              'Whole_weight', 'Shucked_weight', 'Viscera_weight', 
              'Shell_weight', 'Rings']

le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])

X = df.drop('Rings', axis=1).values
y = df['Rings'].values

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=40
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=40
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled   = scaler.transform(X_val)
X_test_scaled  = scaler.transform(X_test)

perceptron = Perceptron(random_state=42, max_iter=2000)
perceptron.fit(X_train_scaled, y_train)
y_val_pred_p = perceptron.predict(X_val_scaled)
acc_val_p = accuracy_score(y_val, y_val_pred_p)
y_test_pred_p = perceptron.predict(X_test_scaled)
acc_test_p = accuracy_score(y_test, y_test_pred_p)
print(f"Perceptron: Validation accuracy = {acc_val_p:.4f}, Test accuracy = {acc_test_p:.4f}")

mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation='relu',
    solver='adam',
    alpha=0.0001,
    learning_rate_init=0.001,
    max_iter=2000,
    early_stopping=True,
    n_iter_no_change=20,
    random_state=40
)
mlp.fit(X_train_scaled, y_train)
y_val_pred_mlp = mlp.predict(X_val_scaled)
acc_val_mlp = accuracy_score(y_val, y_val_pred_mlp)
y_test_pred_mlp = mlp.predict(X_test_scaled)
acc_test_mlp = accuracy_score(y_test, y_test_pred_mlp)
print(f"MLP: Validation accuracy = {acc_val_mlp:.4f}, Test accuracy = {acc_test_mlp:.4f}")

learning_rates = [0.0001, 0.001, 0.01, 0.1]
val_accs_lr = []
for lr in learning_rates:
    m = MLPClassifier(hidden_layer_sizes=(128, 64), learning_rate_init=lr,
                      solver='adam', max_iter=2000, early_stopping=True,
                      n_iter_no_change=20, random_state=40)
    m.fit(X_train_scaled, y_train)
    val_accs_lr.append(accuracy_score(y_val, m.predict(X_val_scaled)))

plt.figure()
plt.plot(learning_rates, val_accs_lr, 'o-')
plt.xscale('log')
plt.xlabel('learning_rate_init')
plt.ylabel('Validation accuracy')
plt.title('Зависимость точности от скорости обучения')
plt.grid(True)
plt.show()

best_lr = learning_rates[np.argmax(val_accs_lr)]
print(f"Лучший learning_rate: {best_lr}")

alphas = [0.00001, 0.0001, 0.001, 0.01, 0.1]
val_accs_alpha = []
for a in alphas:
    m = MLPClassifier(hidden_layer_sizes=(256, 128), alpha=a,
                      solver='adam', max_iter=2000, early_stopping=True,
                      n_iter_no_change=20, random_state=40)
    m.fit(X_train_scaled, y_train)
    val_accs_alpha.append(accuracy_score(y_val, m.predict(X_val_scaled)))

plt.figure()
plt.plot(alphas, val_accs_alpha, 'o-')
plt.xscale('log')
plt.xlabel('alpha (регуляризация)')
plt.ylabel('Validation accuracy')
plt.title('Зависимость точности от параметра регуляризации')
plt.grid(True)
plt.show()

best_alpha = alphas[np.argmax(val_accs_alpha)]
print(f"Лучший alpha: {best_alpha}")

solvers = ['adam', 'sgd', 'lbfgs']
val_accs_solver = []
for s in solvers:
    m = MLPClassifier(hidden_layer_sizes=(128, 64), solver=s,
                      max_iter=2000, early_stopping=True,
                      n_iter_no_change=20, random_state=40)
    m.fit(X_train_scaled, y_train)
    val_accs_solver.append(accuracy_score(y_val, m.predict(X_val_scaled)))

plt.figure()
plt.bar(solvers, val_accs_solver)
plt.xlabel('solver')
plt.ylabel('Validation accuracy')
plt.title('Зависимость точности от функции оптимизации')
plt.grid(True)
plt.show()

best_solver = solvers[np.argmax(val_accs_solver)]
print(f"Лучший solver: {best_solver}")

final_mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    learning_rate_init=best_lr,
    alpha=best_alpha,
    solver=best_solver,
    max_iter=2000,
    early_stopping=True,
    n_iter_no_change=20,
    random_state=40
)
final_mlp.fit(X_train_scaled, y_train)
final_test_acc = accuracy_score(y_test, final_mlp.predict(X_test_scaled))
print(f"Финальная точность лучшей модели на тесте: {final_test_acc:.4f}")