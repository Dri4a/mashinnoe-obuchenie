import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error

df = pd.read_csv('data.txt', sep=r'\s+', header=None)

feature_names = [
    'lp', 'v', 'GTT', 'GTn', 'GGn', 'Ts', 'Tp', 'T48',
    'T1', 'T2', 'P48', 'P1', 'P2', 'Pexh', 'TIC', 'mf'
]
df.columns = feature_names + ['kMc', 'kMt']

X = df[feature_names].values
y = df['kMc'].values
print('Размер X:', X.shape, 'Размер y:', y.shape)

np.random.seed(40)
indices = np.random.permutation(len(X))
split = int(0.8 * len(X))

train_idx = indices[:split]
test_idx  = indices[split:]

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print(f'Обучающая: {X_train.shape[0]} строк, тестовая: {X_test.shape[0]} строк')

lin_model = LinearRegression()
lin_model.fit(X_train, y_train)

y_train_pred = lin_model.predict(X_train)
y_test_pred  = lin_model.predict(X_test)

print('\n=== Линейная регрессия ===')
print(f'R² на train: {r2_score(y_train, y_train_pred):.4f}')
print(f'R² на test : {r2_score(y_test, y_test_pred):.4f}')
print(f'MSE на test: {mean_squared_error(y_test, y_test_pred):.6f}')

degrees = [1, 2, 3, 4, 5]
r2_train_poly, r2_test_poly = [], []

for d in degrees:
    poly = PolynomialFeatures(degree=d, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly  = poly.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_poly, y_train)

    r2_train_poly.append(r2_score(y_train, model.predict(X_train_poly)))
    r2_test_poly.append(r2_score(y_test,  model.predict(X_test_poly)))
    print(f'Степень {d}: R² train = {r2_train_poly[-1]:.4f}, R² test = {r2_test_poly[-1]:.4f}')

plt.figure(figsize=(8, 5))
plt.plot(degrees, r2_train_poly, 'o-', label='Обучающая (train)')
plt.plot(degrees, r2_test_poly,  's-', label='Тестовая (test)')
plt.xlabel('Степень полинома')
plt.ylabel('R²')
plt.title('Полиномиальная регрессия: точность vs степень')
plt.legend()
plt.grid(True)
plt.show()

poly_reg = PolynomialFeatures(degree=3, include_bias=False)
X_train_poly = poly_reg.fit_transform(X_train)
X_test_poly  = poly_reg.transform(X_test)

alphas = np.logspace(-3, 4, 20)
r2_train_ridge, r2_test_ridge = [], []

for a in alphas:
    ridge = Ridge(alpha=a)
    ridge.fit(X_train_poly, y_train)

    r2_train_ridge.append(r2_score(y_train, ridge.predict(X_train_poly)))
    r2_test_ridge.append(r2_score(y_test,  ridge.predict(X_test_poly)))

best_idx = int(np.argmax(r2_test_ridge))
print(f'\n=== Ridge (полином degree=3) ===')
print(f'Лучший alpha = {alphas[best_idx]:.4f}, R² test = {r2_test_ridge[best_idx]:.4f}')

plt.figure(figsize=(8, 5))
plt.semilogx(alphas, r2_train_ridge, 'o-', label='Обучающая (train)')
plt.semilogx(alphas, r2_test_ridge,  's-', label='Тестовая (test)')
plt.xlabel('alpha (коэффициент регуляризации, лог. шкала)')
plt.ylabel('R²')
plt.title('Ridge-регуляризация: точность vs alpha')
plt.legend()
plt.grid(True)
plt.show()