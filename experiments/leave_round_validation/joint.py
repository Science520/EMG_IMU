"""Masked, regularized multivariate regression with a factorized coefficient matrix."""
import numpy as np
from scipy.optimize import minimize, check_grad
from sklearn.preprocessing import StandardScaler


def objective(theta, x, z, mask, rank, penalty):
    n, p = x.shape
    c = z.shape[1]
    a = theta[:p * rank].reshape(p, rank)
    b = theta[p * rank:(p + c) * rank].reshape(c, rank)
    intercept = theta[(p + c) * rank:]
    latent = x @ a
    error = np.where(mask, latent @ b.T + intercept - z, 0.)
    count = mask.sum()
    loss = np.sum(error * error) / count + penalty * (np.sum(a * a) + np.sum(b * b))
    scaled = 2 * error / count
    da = x.T @ (scaled @ b) + 2 * penalty * a
    db = scaled.T @ latent + 2 * penalty * b
    return loss, np.r_[da.ravel(), db.ravel(), scaled.sum(axis=0)]


def predict(x, y, rounds, train, test, rank, penalty, settings):
    assert not (train & test).any() and not set(rounds[train]) & set(rounds[test])
    observed = np.isfinite(y[train])
    train_rounds = rounds[train]
    active = np.array([np.unique(train_rounds[ok]).size >= 2 for ok in observed.T])
    mean = np.full(y.shape[1], np.nan)
    scale = mean.copy()
    output = np.full((test.sum(), y.shape[1]), np.nan)
    if not active.any():
        return output, mean, scale, []
    train_y = y[train][:, active]
    mean[active] = np.nanmean(train_y, axis=0)
    scale[active] = np.maximum(np.nanstd(train_y, axis=0), 1e-8)
    z = (train_y - mean[active]) / scale[active]
    mask = observed[:, active]
    scaler = StandardScaler().fit(x[train])
    xt = scaler.transform(x[train])
    xp = scaler.transform(x[test])
    p, c = xt.shape[1], active.sum()
    rank = min(rank, p, c)
    rng = np.random.default_rng(settings['seed'])
    # Cross-covariance uses sums of observed targets only. The objective still masks every missing entry.
    cross = xt.T @ np.where(mask, z, 0.) / len(xt)
    u, s, vt = np.linalg.svd(cross, full_matrices=False)
    initial = [(u[:, :rank] * np.sqrt(s[:rank]), vt[:rank].T * np.sqrt(s[:rank])),
               (rng.normal(0, .08, (p, rank)), rng.normal(0, .08, (c, rank)))]
    attempts = []
    for a, b in initial:
        start = np.r_[a.ravel(), b.ravel(), np.zeros(c)]
        res = minimize(objective, start, args=(xt, z, mask, rank, penalty), jac=True, method='L-BFGS-B',
                       options={'maxiter': settings['max_iterations'], 'ftol': settings['ftol'],
                                'gtol': settings['gtol']})
        attempts.append(res)
    finite = [i for i, attempt in enumerate(attempts) if np.isfinite(attempt.fun) and np.isfinite(attempt.x).all()]
    chosen = min(finite, key=lambda i: attempts[i].fun) if finite else None
    log = [dict(initialization=i, chosen=i == chosen, success=bool(res.success), iterations=res.nit,
                objective=res.fun, parameters=(p + c) * rank + c, effective_rank=rank, count=int(mask.sum()),
                gradient_inf=np.max(np.abs(res.jac)), status=str(res.message)) for i, res in enumerate(attempts)]
    if chosen is not None:
        theta = attempts[chosen].x
        a = theta[:p * rank].reshape(p, rank)
        b = theta[p * rank:(p + c) * rank].reshape(c, rank)
        output[:, active] = (xp @ a @ b.T + theta[-c:]) * scale[active] + mean[active]
    return output, mean, scale, log


def verify(settings):
    rng = np.random.default_rng(18)
    x = rng.normal(size=(240, 5))
    y = x @ rng.normal(size=(5, 2)) @ rng.normal(size=(2, 4)) + 3
    rounds = np.repeat([1, 2, 3, 4], 60)
    train, test = rounds != 4, rounds == 4
    target = y.copy()
    target[rng.random(y.shape) < .25] = np.nan
    z = target[:12, :3]
    mask = np.isfinite(z)
    theta = rng.normal(0, .2, 5 * 2 + 3 * 2 + 3)
    arguments = (x[:12], z, mask, 2, .005)
    assert check_grad(lambda t: objective(t, *arguments)[0], lambda t: objective(t, *arguments)[1], theta) < 1e-6
    changed = np.where(mask, z, 99999)
    np.testing.assert_equal(objective(theta, *arguments)[0], objective(theta, x[:12], changed, mask, 2, .005)[0])
    np.testing.assert_array_equal(objective(theta, *arguments)[1],
                                  objective(theta, x[:12], changed, mask, 2, .005)[1])
    pred, mean, scale, log = predict(x, target, rounds, train, test, 2, .003, settings)
    target[test] += 10000
    altered = predict(x, target, rounds, train, test, 2, .003, settings)
    np.testing.assert_array_equal(pred, altered[0])
    np.testing.assert_array_equal(mean, altered[1])
    np.testing.assert_array_equal(scale, altered[2])
    assert pred.shape == (60, 4) and np.mean((pred-y[test])**2) < .03 and any(row['success'] for row in log)
    assert all(row['parameters'] == 22 for row in log)
    print('Joint regression gradient, missing-target masking, rank dimensions, convergence and fold isolation passed', flush=True)
