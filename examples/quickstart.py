"""Run from the repository root after `python -m pip install -e .`."""
from stpf import minimize

def loss(x, y):
    return (x - 73)**2 + 3*(y - 31)**2

if __name__ == "__main__":
    result = minimize(loss, width=100, budget=500, seed=42, method="f02e-credit")
    print("Best point:", result.x)
    print("Best loss:", result.fun)
    print("Distinct objective evaluations:", result.nfev)
