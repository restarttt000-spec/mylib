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
    """
    Gradients of the cost with respect to w and b.
    X: (m, n) data, y: (m,) targets, w: (n,) weights, b: scalar bias
    Returns: dj_dw (n,), dj_db (scalar)
    """
    m,n=X.shape
    error=(X@w+b)-y # array of shape(m,)
    dj_dw=(1/m)*(X.T@error)
    dj_db=(1/m)*np.sum(error)
    return dj_dw,dj_db

def gradient_descent(X, y, w_in, b_in, alpha, num_iters,verbose=False):
    """
    Runs gradient descent to learn w and b.
    w_in: (n,) starting weights, b_in: starting bias
    alpha: learning rate, num_iters: number of steps
    Returns: w (n,), b (scalar), J_history (list of costs)
    """


    # first create a copy of original w and b
    w=w_in.copy()
    b=b_in
    J_history=[]
    for i in range(num_iters):
        dj_dw,dj_db=compute_gradient(X,y,w,b)
        w=w-alpha*dj_dw
        b=b-alpha*dj_db

        if i<100000:
            J_history.append(compute_cost(X,y,w,b))
        if verbose and i%max(1,num_iters//10)==0:
            print(f"Iteration {i}: Cost= {J_history[-1]:.4e}")
    return w,b,J_history

def predict(X, w, b):
    """
    Predictions for linear regression.
    X: (m, n) data, w: (n,) weights, b: scalar bias
    Returns: (m,) predictions
    """

    return X@w+b


class LinearRegression:
    def __init__(self, alpha=0.01, num_iters=1000, verbose=False):
        # settings, saved inside the model
        self.alpha = alpha
        self.num_iters = num_iters
        self.verbose = verbose
        # learned values, empty until fit() is called
        self.w = None
        self.b = None
        self.J_history = None

    def fit(self, X, y):
        n=X.shape[1]
        w_init=np.zeros(n)
        b_init=0.0
        self.w,self.b,self.J_history=gradient_descent(X,y,w_init,b_init,self.alpha, self.num_iters, self.verbose)
        return self

    def predict(self, X):
        return predict(X,self.w,self.b)

    

