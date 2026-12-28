# Can we trust results after filling in missing data?

**Main finding:** in this simulation, the method with the most accurate guesses gave the least trustworthy result. Random forest imputation had the lowest error, but its 95% confidence intervals contained the true value only 60% of the time.

![Error of the guesses against coverage](chart.png)

## Question

When values are missing, we often fill them in and continue the analysis as if the data were complete. Do 95% confidence intervals still contain the true value 95% of the time?

## Method

1. Simulate 200 people with a linear model where the true effect of `x` on `y` is known (1.0).
2. Remove 30% of the `x` values, more often when `y` is high (missing at random).
3. Fill the holes with three methods: the average, a random forest, and multiple imputation with 20 datasets.
4. Refit the regression and check whether the 95% interval contains the true effect.
5. Repeat 500 times. The share of intervals that contain the true effect is the **coverage**.

## Results

| Method | Error of the guesses (RMSE) | Coverage (target: 0.95) |
|---|---|---|
| Complete data | - | 0.95 |
| Average | 1.19 | 0.89 |
| Random forest | **0.80** | 0.60 |
| Multiple imputation | 1.01 | **0.96** |

## Why does this happen?

The random forest makes one good guess for each hole, and the regression then treats that guess as a real measurement. The guesses are too regular, so the estimate is biased and the interval is too narrow.

Multiple imputation makes 20 different guesses. When the results disagree, Rubin's rules make the interval wider, so the uncertainty about the missing values is kept.

## Limitations

- The data is simulated, with one sample size and a linear model.
- Only one variable has missing values.
- Multiple imputation has an advantage here, because its model matches the way the data was created.
- The random forest was used for single imputation only. Combining it with multiple imputation could give better coverage.

## Run it

```
pip install -r requirements.txt
python step3.py
```

- `step1.py`: complete data against the average
- `step2.py`: adds the random forest
- `step3.py`: adds multiple imputation and creates the chart

## Note

I built this project to learn about missing data and uncertainty.