##############################################################
#       Hinger Project Part 7                                #
#       Group Number: B11                                    #
#       Student ID's: 100500790, 100391384, 100393258        #
##############################################################

import math
import heapq

class KNN:
    def __init__(self, k=5, metric="euclidean", weights="uniform"):
        self.k = k
        self.metric = metric
        self.weights = weights
        self.X_train = None
        self.y_train = None
        self.classes_ = None

    @staticmethod
    def _euclidean(a, b):
        total = 0.0
        for ai, bi in zip(a, b):
            diff = ai - bi
            total += diff * diff
        return math.sqrt(total)

    @staticmethod
    def _manhattan(a, b):
        total = 0.0
        for ai, bi in zip(a, b):
            total += abs(ai - bi)
        return total

    def _metric_selection(self):
        if self.metric == "euclidean":
            return self._euclidean
        if self.metric == "manhattan":
            return self._manhattan
        raise ValueError(f"Unknown metric: {self.metric!r}")

    def fit(self, X, y):
        if len(X) != len(y):
            raise ValueError("X and y must be the same length.")
        if len(X) == 0:
            raise ValueError("Cannot fit on an empty dataset.")
        self.X_train = X
        self.y_train = y
        self.classes_ = sorted(set(y))
        return self

    def _neighbours(self, x):
        dist = self._metric_selection()
        pairs = ((dist(x, row), label)
                    for row, label in zip(self.X_train, self.y_train))
        k = min(self.k, len(self.X_train))
        return heapq.nsmallest(k, pairs)

    def _vote_weights(self, neighbours):
        if self.weights == "uniform":
            return [1.0] * len(neighbours)
        if self.weights == "distance":
            if any(d == 0 for d, _ in neighbours):
                return [1.0 if d == 0 else 0.0 for d, _ in neighbours]
            return [1.0 / d for d, _ in neighbours]
        raise ValueError(f"Unknown weights: {self.weights!r}")

    def predict_proba(self, X):
        if self.X_train is None:
            raise RuntimeError("Call fit() before predict.")
        column = {c: i for i, c in enumerate(self.classes_)}
        result = []
        for x in X:
            neighbours = self._neighbours(x)
            weights = self._vote_weights(neighbours)
            votes = [0.0] * len(self.classes_)
            for (_, label), w in zip(neighbours, weights):
                votes[column[label]] += w
            total = sum(votes)
            result.append([v / total for v in votes])
        return result

    def predict(self, X):
        probs = self.predict_proba(X)
        labels = []
        for p in probs:
            best = max(range(len(p)), key=lambda i: p[i])
            labels.append(self.classes_[best])
        return labels


    def get_params(self):
        return {"k": self.k, "metric": self.metric, "weights": self.weights}

    def set_params(self, **params):
        for name, value in params.items():
            setattr(self, name, value)
        return self