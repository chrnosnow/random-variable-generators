# Random Variable Generators

This project implements several random variable generators in Python and validates them using the sample mean and sample
variance (empirical mean and variance) against their theoretical values.

The following distributions and algorithms are included:

- Exponential distribution `Exp(λ)` using a rejection-based algorithm (third rejection theorem).
- Poisson distribution `Poisson(λ)` via:
    - Knuth's product-of-uniforms method.
    - Binomial approximation, including an optimized NumPy-based version.
- Bernoulli distribution `Bernoulli(p)`.
- Binomial distribution `Binom(n, p)` as a sum of Bernoulli variables.
- Validation utilities to compare empirical and theoretical statistics.

---

## Requirements

- Python 3.10+ (any modern Python 3 should work).
- NumPy

## How to run

1. Clone the repository:

```bash
git clone https://github.com/<your-username>/random-variable-generators.git
cd random-variable-generators
```

2. Install dependencies:

```bash
pip install numpy
```

3. Run the script:

```bash
python main.py
```