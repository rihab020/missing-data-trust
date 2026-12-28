import numpy as np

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

ok_full, ok_mean = 0, 0
for i in range(1000):
    # 1. create data
    z = rng.normal(size=n)
    x = 0.5 * z + rng.normal(size=n)
    y = 1 + true_value * x + z + rng.normal(size=n)

    # 2. delete 30% of x, mostly where y is high
    chance = 1 / (1 + np.exp(-(y - y.mean())))
    lost = rng.choice(n, size=60, replace=False, p=chance / chance.sum())
    x_filled = x.copy()
    x_filled[lost] = np.nan

    # 3. fill the holes with the average
    x_filled[lost] = np.nanmean(x_filled)

    # 4. does the interval contain the right answer?
    low, high = interval(x, z, y)
    ok_full += low <= true_value <= high
    low, high = interval(x_filled, z, y)
    ok_mean += low <= true_value <= high

print("Complete data:", ok_full / 1000)
print("Holes filled with the average:", ok_mean / 1000)