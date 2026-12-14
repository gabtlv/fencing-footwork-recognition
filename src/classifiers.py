"""
The three families of classifiers we compare. All share fit(X, y) /
predict(X) so the evaluation code treats them the same way.

  RuleClassifier   coaching knowledge written as if-then rules on the window
                   statistics. The rule STRUCTURE is fixed; only the
                   thresholds are tuned on the training folds.
  make_svm / make_rf  classical ML on the window statistics (scikit-learn)
  TCNClassifier    a small 1D temporal convolutional network on the
                   resampled feature sequence (PyTorch, optional)
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dataset import stats_names


# ----------------------------------------------------------------- rules
class RuleClassifier:
    """Decision list, checked in order:
        lunge     front knee bends below t_knee AND stance grows past t_stance
                  AND hips move forward faster than t_lunge_v
        recovery  hips move backward AND stance shrinks by more than t_shrink
        advance   mean hip velocity > t_move
        retreat   mean hip velocity < -t_move
        en_garde  otherwise
    Labels that do not appear in training are skipped."""

    PARAMS = ["t_knee", "t_stance", "t_lunge_v", "t_shrink", "t_move"]

    def __init__(self):
        self.names = stats_names()
        self.p = {}

    def _col(self, X, name):
        return X[:, self.names.index(name)]

    def _predict(self, X, p):
        knee_min = self._col(X, "front_knee_deg__min")
        stance_max = self._col(X, "stance_width__max")
        v_max = self._col(X, "hip_vel__max")
        v_mean = self._col(X, "hip_vel__mean")
        d_stance = self._col(X, "stance_width__delta")
        out = np.full(len(X), "en_garde", dtype=object)
        out[v_mean < -p["t_move"]] = "retreat"
        out[v_mean > p["t_move"]] = "advance"
        out[(v_mean < 0) & (d_stance < -p["t_shrink"])] = "recovery"
        out[(knee_min < p["t_knee"]) & (stance_max > p["t_stance"])
            & (v_max > p["t_lunge_v"])] = "lunge"
        return out

    def fit(self, X, y):
        X = np.nan_to_num(X)
        q = lambda name, qs: np.unique(np.quantile(self._col(X, name), qs))
        grid = {
            "t_knee": q("front_knee_deg__min", [.1, .2, .3, .4, .5]),
            "t_stance": q("stance_width__max", [.5, .6, .7, .8, .9]),
            "t_lunge_v": q("hip_vel__max", [.5, .6, .7, .8, .9]),
            "t_shrink": q("stance_width__delta", [.1, .2, .3]) * -1,
            "t_move": np.abs(q("hip_vel__mean", [.6, .7, .8, .9])),
        }
        p = {k: v[len(v) // 2] for k, v in grid.items()}
        best = -1
        for _ in range(3):                       # coordinate ascent on macro-F1
            for k in self.PARAMS:
                for v in grid[k]:
                    trial = dict(p, **{k: v})
                    s = f1_score(y, self._predict(X, trial), average="macro", zero_division=0)
                    if s > best:
                        best, p = s, trial
        self.p = p
        return self

    def predict(self, X):
        return self._predict(np.nan_to_num(X), self.p)


# ------------------------------------------------------- classical ML
def make_svm():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced"))


def make_rf(seed=0):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                class_weight="balanced_subsample",
                                                random_state=seed, n_jobs=-1))


# ---------------------------------------------------------- temporal net
try:
    import torch
    import torch.nn as nn
    HAVE_TORCH = True
except ImportError:                              # TCN is optional
    HAVE_TORCH = False


if HAVE_TORCH:
    class _TCN(nn.Module):
        """3 dilated 1D conv blocks (dilation 1, 2, 4) -> global average
        pooling -> linear layer. Receptive field covers the whole window."""
        def __init__(self, n_in, n_cls, width=32, dropout=0.2):
            super().__init__()
            layers, c = [], n_in
            for d in (1, 2, 4):
                layers += [nn.Conv1d(c, width, 3, padding=d, dilation=d),
                           nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(dropout)]
                c = width
            self.body = nn.Sequential(*layers)
            self.head = nn.Linear(width, n_cls)

        def forward(self, x):                    # x: (B, T, F)
            h = self.body(x.transpose(1, 2))     # (B, width, T)
            return self.head(h.mean(dim=2))


class TCNClassifier:
    def __init__(self, epochs=80, lr=3e-3, batch=64, seed=0):
        if not HAVE_TORCH:
            raise ImportError("PyTorch is not installed (pip install torch)")
        self.epochs, self.lr, self.batch, self.seed = epochs, lr, batch, seed

    def _norm(self, X):
        X = np.where(np.isnan(X), self.mu, X)
        return (X - self.mu) / self.sd

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.classes_ = np.unique(y)
        idx = {c: i for i, c in enumerate(self.classes_)}
        self.mu = np.nanmean(X, axis=(0, 1))
        self.sd = np.nanstd(X, axis=(0, 1)) + 1e-6
        Xt = torch.tensor(self._norm(X), dtype=torch.float32)
        yt = torch.tensor([idx[c] for c in y])
        counts = np.bincount(yt.numpy(), minlength=len(self.classes_))
        w = torch.tensor(len(y) / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32)
        self.net = _TCN(X.shape[2], len(self.classes_))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss(weight=w)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), self.batch):
                b = perm[i:i + self.batch]
                if len(b) < 2:
                    continue
                opt.zero_grad()
                loss_fn(self.net(Xt[b]), yt[b]).backward()
                opt.step()
        return self

    def predict(self, X):
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.tensor(self._norm(X), dtype=torch.float32))
        return self.classes_[out.argmax(1).numpy()]


# Name -> (constructor, which input it uses)
MODELS = {
    "Rule-based": (RuleClassifier, "stats"),
    "SVM (RBF)": (make_svm, "stats"),
    "Random forest": (make_rf, "stats"),
}
if HAVE_TORCH:
    MODELS["TCN"] = (TCNClassifier, "seq")
