import numpy as np


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class LSTM:
    def __init__(self, n_in, n_hidden, seed):
        rng = np.random.default_rng(seed)
        k = 1.0 / np.sqrt(n_hidden)
        self.n_in, self.n_hidden = n_in, n_hidden
        self.params = {
            "W": rng.uniform(-k, k, (n_in + n_hidden, 4 * n_hidden)),
            "b": np.zeros(4 * n_hidden),
            "V": rng.uniform(-k, k, (n_hidden, 1)),
            "c": np.zeros(1),
        }
        self.params["b"][n_hidden : 2 * n_hidden] = 1.0

    def forward(self, X):
        W, b = self.params["W"], self.params["b"]
        n, steps, _ = X.shape
        H = self.n_hidden
        h = np.zeros((n, H))
        c = np.zeros((n, H))
        cache = []
        for t in range(steps):
            xh = np.concatenate([X[:, t, :], h], axis=1)
            z = xh @ W + b
            i = sigmoid(z[:, :H])
            f = sigmoid(z[:, H : 2 * H])
            g = np.tanh(z[:, 2 * H : 3 * H])
            o = sigmoid(z[:, 3 * H :])
            c_new = f * c + i * g
            tc = np.tanh(c_new)
            h = o * tc
            cache.append((xh, i, f, g, o, c, tc))
            c = c_new
        out = h @ self.params["V"] + self.params["c"]
        return out[:, 0], (cache, h)

    def backward(self, state, dy):
        cache, h_last = state
        W, V = self.params["W"], self.params["V"]
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        grads["V"] = h_last.T @ dy[:, None]
        grads["c"] = np.array([dy.sum()])
        dh = dy[:, None] @ V.T
        dc = np.zeros_like(dh)
        for xh, i, f, g, o, c_prev, tc in reversed(cache):
            do = dh * tc
            dc = dc + dh * o * (1.0 - tc * tc)
            di = dc * g
            dg = dc * i
            df = dc * c_prev
            dz = np.concatenate(
                [di * i * (1 - i), df * f * (1 - f), dg * (1 - g * g), do * o * (1 - o)], axis=1
            )
            grads["W"] += xh.T @ dz
            grads["b"] += dz.sum(axis=0)
            dh = (dz @ W.T)[:, self.n_in :]
            dc = dc * f
        return grads

    def loss_and_grads(self, X, y):
        pred, state = self.forward(X)
        err = pred - y
        loss = float(np.mean(err * err))
        grads = self.backward(state, 2.0 * err / len(y))
        return loss, grads

    def predict(self, X, batch=4096):
        out = [self.forward(X[a : a + batch])[0] for a in range(0, len(X), batch)]
        return np.concatenate(out) if out else np.zeros(0)


class Adam:
    def __init__(self, params, lr, clip):
        self.lr, self.clip, self.t = lr, clip, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        norm = np.sqrt(sum(float((g * g).sum()) for g in grads.values()))
        scale = min(1.0, self.clip / (norm + 1e-12))
        self.t += 1
        for k in params:
            g = grads[k] * scale
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            mh = self.m[k] / (1 - 0.9**self.t)
            vh = self.v[k] / (1 - 0.999**self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def fit_predict(X_train, y_train, X_test, lc, seed):
    rng = np.random.default_rng(seed)
    mu = X_train.reshape(-1, X_train.shape[2]).mean(axis=0)
    sd = X_train.reshape(-1, X_train.shape[2]).std(axis=0) + 1e-8
    ym, ys = y_train.mean(), y_train.std() + 1e-8
    Xs = ((X_train - mu) / sd).astype(np.float64)
    ysd = (y_train - ym) / ys
    n_val = max(int(len(Xs) * lc["val_share"]), 1)
    Xt, yt = Xs[:-n_val], ysd[:-n_val]
    Xv, yv = Xs[-n_val:], ysd[-n_val:]
    net = LSTM(Xs.shape[2], lc["hidden"], seed)
    opt = Adam(net.params, lc["learning_rate"], lc["clip"])
    best, best_params, wait = np.inf, None, 0
    for _ in range(lc["epochs"]):
        order = rng.permutation(len(Xt))
        for a in range(0, len(order), lc["batch"]):
            idx = order[a : a + lc["batch"]]
            _, grads = net.loss_and_grads(Xt[idx], yt[idx])
            opt.step(net.params, grads)
        val = float(np.mean((net.predict(Xv) - yv) ** 2))
        if val < best - 1e-5:
            best, wait = val, 0
            best_params = {k: v.copy() for k, v in net.params.items()}
        else:
            wait += 1
            if wait >= lc["patience"]:
                break
    net.params = best_params
    resid = (yv - net.predict(Xv)) * ys
    pred = net.predict(((X_test - mu) / sd).astype(np.float64)) * ys + ym
    return pred, float(np.mean(np.exp(resid)))
