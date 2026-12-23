import numpy as np

def preprocess_vo_matrix(counts: np.ndarray) -> np.ndarray:
    logged = np.log1p(counts.astype(np.float64))
    norms = np.linalg.norm(logged, axis = 1, keepdims = True)
    norms[norms == 0.0] = 1.0
    return logged / norms


class KohonenSOM:
    def __init__(self, rows: int = 5, cols: int = 10, input_dim: int = 100, seed: int = 42) -> None:
        self.rows = rows
        self.cols = cols
        self.n_neurons = rows * cols
        self.input_dim = input_dim
        self.rng = np.random.default_rng(seed)

        weights = self.rng.random((self.n_neurons, input_dim))
        self.weights = weights / np.linalg.norm(weights, axis = 1, keepdims = True)

        coords = np.array([(r, c) for r in range(rows) for c in range(cols)], dtype = np.float64)
        diff = coords[:, None, :] - coords[None, :, :]
        self.grid_dist_sq = np.sum(diff ** 2, axis = 2)

    def fit(self, X: np.ndarray, epochs: int = 60, lr_start: float = 0.5, lr_end: float = 0.01, 
            sigma_start: float = 3.0, sigma_end: float = 0.5) -> None:
        n_samples = X.shape[0]
        total_steps = epochs * n_samples
        step = 0

        for _ in range(epochs):
            order = self.rng.permutation(n_samples)
            for idx in order:
                progress = step/max(total_steps - 1, 1)
                lr = lr_start*((lr_end/lr_start)**progress)
                sigma = sigma_start*((sigma_end/sigma_start)**progress)

                x = X[idx]
                dists_sq = np.sum((self.weights - x)**2, axis = 1)
                bmu = int(np.argmin(dists_sq))

                neighborhood = np.exp(-self.grid_dist_sq[bmu]/(2.0*sigma**2))[:, None]
                self.weights += lr*neighborhood*(x - self.weights)
                step += 1

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dists = np.linalg.norm(X[:, None, :] - self.weights[None, :, :], axis = 2)
        bmus = np.argmin(dists, axis = 1)
        bmu_dists = dists[np.arange(len(X)), bmus]
        return bmus, bmu_dists