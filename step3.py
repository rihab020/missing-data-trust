import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import RandomForestRegressor

rng = np.random.default_rng(1)
n = 200              # number of people
true_value = 1.0     # the right answer, which we choose
reps = 500           # number of repetitions
m = 20               # number of filled datasets in multiple imputation

def fit(x, z, y):
    # fit y = a + b*x + c*z, return b and its variance
    X = np.column_stack([np.ones(n), x, z])
    inv = np.linalg.inv(X.T @ X)
    coef = inv @ X.T @ y
    error = y - X @ coef
    return coef[1], error @ error / (n - 3) * inv[1, 1]

def interval(datasets, z, y):
    # 95% interval. Several datasets are combined with Rubin's rules
    results = np.array([fit(x, z, y) for x in datasets])
    b = results[:, 0].mean()
    variance = results[:, 1].mean()
    df = n - 3
    if len(datasets) > 1:
        extra = (1 + 1 / m) * results[:, 0].var(ddof=1)   # disagreement between datasets
        variance = variance + extra
        df = (m - 1) * (variance / extra) ** 2
    half = stats.t.ppf(0.975, df) * np.sqrt(variance)
    return b - half, b + half

def fill_mean(x_holes, z, y):
    return [np.where(np.isnan(x_holes), np.nanmean(x_holes), x_holes)]

def fill_forest(x_holes, z, y):
    lost = np.isnan(x_holes)
    inputs = np.column_stack([z, y])
    model = RandomForestRegressor(n_estimators=100, random_state=0)
    model.fit(inputs[~lost], x_holes[~lost])
    x_filled = x_holes.copy()
    x_filled[lost] = model.predict(inputs[lost])
    return [x_filled]

def fill_multiple(x_holes, z, y):
    # predict x from z and y, but add uncertainty, m times
    lost = np.isnan(x_holes)
    A = np.column_stack([np.ones(n), z, y])
    known, target = A[~lost], x_holes[~lost]
    inv = np.linalg.inv(known.T @ known)
    coef = inv @ known.T @ target
    error = target - known @ coef
    free = len(target) - 3
    datasets = []
    for _ in range(m):
        s2 = error @ error / rng.chisquare(free)               # uncertain noise level
        c = rng.multivariate_normal(coef, s2 * inv)            # uncertain model
        x_filled = x_holes.copy()
        x_filled[lost] = A[lost] @ c + rng.normal(0, np.sqrt(s2), lost.sum())
        datasets.append(x_filled)
    return datasets

methods = {"Average": fill_mean, "Random forest": fill_forest,
           "Multiple imputation": fill_multiple}
coverage = {name: 0 for name in methods}
error = {name: 0 for name in methods}
ok_full = 0

for i in range(reps):
    # create data
    z = rng.normal(size=n)
    x = 0.5 * z + rng.normal(size=n)
    y = 1 + true_value * x + z + rng.normal(size=n)

    # delete 30% of x, mostly where y is high
    chance = 1 / (1 + np.exp(-(y - y.mean())))
    lost = rng.choice(n, size=60, replace=False, p=chance / chance.sum())
    x_holes = x.copy()
    x_holes[lost] = np.nan

    low, high = interval([x], z, y)
    ok_full += low <= true_value <= high

    for name, fill in methods.items():
        datasets = fill(x_holes, z, y)
        low, high = interval(datasets, z, y)
        coverage[name] += (low <= true_value <= high) / reps
        error[name] += np.mean([np.sqrt(np.mean((d[lost] - x[lost]) ** 2))
                                for d in datasets]) / reps

print("Complete data: coverage", round(ok_full / reps, 3))
for name in methods:
    print(f"{name}: coverage {coverage[name]:.3f}, error {error[name]:.3f}")

# chart
plt.figure(figsize=(7, 5))
for name in methods:
    plt.scatter(error[name], coverage[name], s=120)
    plt.annotate(name, (error[name], coverage[name]), xytext=(0, -20),
                 textcoords="offset points", ha="center")
plt.axhline(0.95, color="grey", linestyle="--")
plt.text(0.61, 0.96, "Target: 95%", color="grey")
plt.xlim(0.6, 1.4)
plt.ylim(0.4, 1.02)
plt.xlabel("Error of the guesses (lower is better)")
plt.ylabel("Coverage of the 95% interval")
plt.title("The most accurate method is the least trustworthy")
plt.tight_layout()
plt.savefig("chart.png", dpi=200)