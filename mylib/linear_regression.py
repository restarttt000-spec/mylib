import numpy as np

def compute_cost(X,y,w,b):
    """
    Mean squared error cost for linear regression.
    X: (m, n) data, y: (m,) targets, w: (n,) weights, b: scalar bias
    Returns: cost (scalar)
    """
    m=X.shape[0]
    f_wb=np.zeros(m)
    f_wb= X@w+b
    cost=np.sum((f_wb-y)**2)
    cost/=2*m
    return cost


def compute_gradient(X,y,w,b):
    