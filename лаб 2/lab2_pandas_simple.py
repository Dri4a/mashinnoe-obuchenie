from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


folder = Path(__file__).parent
csv_file = folder / "lab2_data.csv"
filtered_file = folder / "lab2_filter.csv"

x1_values = np.linspace(-10, 10, 41)
x2_values = np.linspace(-5, 5, 41)
x1_grid, x2_grid = np.meshgrid(x1_values, x2_values)
y_grid = np.sin(x1_grid + x2_grid)

df = pd.DataFrame({"x1": x1_grid.ravel(), "x2": x2_grid.ravel(), "y": y_grid.ravel()})
df.to_csv(csv_file, index=False)

data = pd.read_csv(csv_file)

print(data[["x1", "x2", "y"]].agg(["mean", "min", "max"]))

mean_x1 = data["x1"].mean()
mean_x2 = data["x2"].mean()

filtered = data[(data["x1"] < mean_x1) | (data["x2"] < mean_x2)]
filtered.to_csv(filtered_file, index=False)

x2_const = 0
x1_const = 0

data_x2_const = data[np.isclose(data["x2"], x2_const)]
data_x1_const = data[np.isclose(data["x1"], x1_const)]

plt.figure()
plt.plot(data_x2_const["x1"], data_x2_const["y"], marker="o")
plt.xlabel("x1")
plt.ylabel("y")
plt.title("y(x1), x2 = const")
plt.grid(True)

plt.figure()
plt.plot(data_x1_const["x2"], data_x1_const["y"], marker="o")
plt.xlabel("x2")
plt.ylabel("y")
plt.title("y(x2), x1 = const")
plt.grid(True)

x1_grid = np.linspace(-10, 10, 80)
x2_grid = np.linspace(-5, 5, 80)
x1_mesh, x2_mesh = np.meshgrid(x1_grid, x2_grid)
y_mesh = np.sin(x1_mesh + x2_mesh)

fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(x1_mesh, x2_mesh, y_mesh, cmap="viridis")
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_zlabel("y")
ax.set_title("y = sin(x1 + x2)")

plt.show()
