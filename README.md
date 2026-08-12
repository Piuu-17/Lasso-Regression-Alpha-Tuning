# Lasso Regression & Alpha Tuning

A Python-based exploration of **L1 Regularization (Lasso Regression)** using `scikit-learn` and `matplotlib`. This repository analyzes how varying the penalty parameter (`alpha`) affects coefficient shrinkage, regression fit, and optimization convergence compared to standard Ordinary Least Squares (OLS) Linear Regression.


##  Features

- **Synthetic Dataset Generation:** Generates non-linear and noisy continuous targets using `make_regression`.
- **Baseline OLS Model:** Fits standard `LinearRegression` to establish baseline slope (`coef_`) and intercept (`intercept_`).
- **Hyperparameter Analysis:** Evaluates Lasso across multiple penalization strengths (`alpha = [0, 1, 5, 10, 30]`).
- **Convergence Behavior:** Demonstrates why setting `alpha=0` in coordinate descent triggers numerical warnings and why OLS is preferred for unregularized fits.
- **Visualizations:** Generates comparative regression plots displaying decision boundary shifts across regularizations.

## Quick Usage Information

import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso, LinearRegression

# Generate data
X, y = make_regression(n_samples=100, n_features=1, noise=20, random_state=13)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Fit Lasso across various alpha levels
alphas = [0, 1, 5, 10, 30]
plt.scatter(X, y)

for a in alphas:
    model = Lasso(alpha=a)
    model.fit(X_train, y_train)
    plt.plot(X_test, model.predict(X_test), label=f'alpha={a}')

## Key Findings-

**Slope Shrinkage: As alpha increases from $0$ to $30$, the fitted regression line flattens, driving feature coefficients toward zero.
**Alpha=0 Warning: Coordinate descent solvers fail to converge efficiently when L1 = 0; use LinearRegression() or Ridge() for unregularized/L2 models instead.

plt.legend()
plt.show()
