import numpy as np


def gradient_descent(X, y, w_in, b_in, alpha, num_iters,
                     grad_fn, cost_fn,
                     verbose=False, record_every=None, tol=None):
    """
    Shared gradient descent for any model (linear, logistic, ...).

    grad_fn(X, y, w, b) -> (dj_dw, dj_db)
    cost_fn(X, y, w, b) -> scalar cost
    record_every: compute/store the cost only every this many iterations
                  (default: about 100 points in total)
    tol: stop early if the cost changes by less than tol between two
         recorded points (None = never stop early)
    Returns: w, b, J_history (list of ~100 costs), iters_run
    """
    w = w_in.copy()
    b = b_in
    if record_every is None:
        record_every = max(1, num_iters // 100)

    J_history = []
    prev_cost = np.inf
    iters_run = 0

    for i in range(num_iters):
        dj_dw, dj_db = grad_fn(X, y, w, b)   # the only heavy step
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
        iters_run = i + 1

        # cost is computed only at checkpoints, not every iteration
        if i % record_every == 0 or i == num_iters - 1:
            cost = cost_fn(X, y, w, b)
            J_history.append(cost)

            if verbose and len(J_history) % 10 == 1:
                print(f"Iteration {i}: Cost = {cost:.4e}")

            if not np.isfinite(cost):
                raise ValueError("Cost became nan/inf: learning rate is "
                                 "too high or features are not scaled.")
            if tol is not None and abs(prev_cost - cost) < tol:
                break
            prev_cost = cost

    return w, b, J_history, iters_run
