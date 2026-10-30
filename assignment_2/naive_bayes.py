"""Mixed Gaussian/categorical Naive Bayes implemented without sklearn NB."""
import numpy as np
from scipy.special import logsumexp

LEVELS = ('A', 'B', 'C', 'D')  # Known sensor schema, not inferred from test data.
FEATURES = ('f1', 'f2', 'f3', 'f4', 'cat')


class NaiveBayes:
    """Gaussian numeric likelihoods and additive categorical smoothing."""
    def __init__(self, features=FEATURES, alpha=1.0):
        self.features = tuple(features)
        self.alpha = alpha

    def fit(self, x, y):
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError('alpha must be finite and nonnegative')
        if not self.features or not set(self.features) <= set(FEATURES):
            raise ValueError('Choose nonempty known feature subset')
        y = np.asarray(y)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError('NaiveBayes requires both classes in training')
        if len(x) != len(y):
            raise ValueError('X/y length mismatch')
        self.numeric = [f for f in self.features if f != 'cat']
        self.priors = np.array([(y == c).mean() for c in (0, 1)])
        self.means, self.variances, self.cat_prob = [], [], []
        for c in (0, 1):
            rows = x.loc[y == c]
            if self.numeric and len(rows) < 2:
                raise ValueError('Sample variance requires two observations per class')
            values = rows[self.numeric].to_numpy(dtype=float)
            self.means.append(values.mean(axis=0))
            self.variances.append(np.maximum(values.var(axis=0, ddof=1), 1e-9))
            counts = np.array([(rows['cat'] == level).sum() for level in LEVELS])
            self.cat_prob.append((counts+self.alpha)/(len(rows)+len(LEVELS)*self.alpha))
        self.means, self.variances = np.array(self.means), np.array(self.variances)
        self.cat_prob = np.array(self.cat_prob)
        return self

    def predict_proba(self, x):
        values = x[self.numeric].to_numpy(dtype=float)
        scores = np.empty((len(x), 2))
        if 'cat' in self.features:
            if not x['cat'].isin(LEVELS).all():
                raise ValueError('Category outside known sensor schema')
            indices = np.array([LEVELS.index(v) for v in x['cat']])
        for c in (0, 1):
            var = self.variances[c]
            scores[:, c] = np.log(self.priors[c]) - 0.5*np.sum(
                np.log(2*np.pi*var)+(values-self.means[c])**2/var, axis=1)
            if 'cat' in self.features:
                with np.errstate(divide='ignore'):
                    scores[:, c] += np.log(self.cat_prob[c, indices])
        normalizer = logsumexp(scores, axis=1, keepdims=True)
        if not np.isfinite(normalizer).all():
            raise ValueError('All class likelihoods are zero; use smoothing')
        return np.exp(scores-normalizer)

    def predict(self, x):
        return self.predict_proba(x).argmax(axis=1)
