import numpy as np
from sklearn.ensemble import RandomForestRegressor

rng = np.random.default_rng(1)
n = 200              # number of people
true_value = 1.0     # the right answer, which we choose

def interval(x, z, y):
    # fit y = a + b*x + c*z, return the 95% interval for b
    X = np.column_stack([np.ones(n), x, z])
    inv = np.linalg.inv(X.T @ X)
    coef = inv @ X.T @ y
    error = y - X @ coef
    se = np.sqrt(error @ error / (n - 3) * inv[1, 1])
    return coef[1] - 1.97 * se, coef[1] + 1.97 * se

def fill_forest(x_holes, z, y):
    lost = np.isnan(x_holes)
    inputs = np.column_stack([z, y])
    model = RandomForestRegressor(n_estimators=100, random_state=0)
    model.fit(inputs[~lost], x_holes[~lost])       # learn from the known values
    x_filled = x_holes.copy()
    x_filled[lost] = model.predict(inputs[lost])   # guess the missing ones
    return x_filled

reps = 300
ok_full, ok_mean, ok_forest = 0, 0, 0
err_mean, err_forest = 0, 0
for i in range(reps):
    # 1. create data
    z = rng.normal(size=n)
    x = 0.5 * z + rng.normal(size=n)
    y = 1 + true_value * x + z + rng.normal(size=n)

    # 2. delete 30% of x, mostly where y is high
    chance = 1 / (1 + np.exp(-(y - y.mean())))
    lost = rng.choice(n, size=60, replace=False, p=chance / chance.sum())
    x_holes = x.copy()
    x_holes[lost] = np.nan

    # 3. fill the holes in two ways
    x_mean = np.where(np.isnan(x_holes), np.nanmean(x_holes), x_holes)
    x_forest = fill_forest(x_holes, z, y)

    # 4. how far are the guesses from the real values?
    err_mean += np.sqrt(np.mean((x_mean[lost] - x[lost]) ** 2))
    err_forest += np.sqrt(np.mean((x_forest[lost] - x[lost]) ** 2))

    # 5. does the interval contain the right answer?
    low, high = interval(x, z, y)
    ok_full += low <= true_value <= high
    low, high = interval(x_mean, z, y)
    ok_mean += low <= true_value <= high
    low, high = interval(x_forest, z, y)
    ok_forest += low <= true_value <= high

print("Coverage (should be 0.95)")
print("  Complete data:", round(ok_full / reps, 3))
print("  Average:      ", round(ok_mean / reps, 3))
print("  Random forest:", round(ok_forest / reps, 3))
print("Average error of the guesses (lower is better)")
print("  Average:      ", round(err_mean / reps, 3))
print("  Random forest:", round(err_forest / reps, 3))