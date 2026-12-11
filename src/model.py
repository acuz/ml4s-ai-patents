"""Hierarchical prediction has two levels

1. One logistic regression predicts whether AI is present
2. If AI is present, four logistic regressions independently predict Core method,
   Enabler, Embedded and Tool. If none is positive, assign Context only

The classifier supports titles and abstracts with an optional separate
field for keyword-centered claim snippets
"""

import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_consistent_length


ROLES = ("core_method", "enabler", "embedded", "tool")
TARGETS = ("ai_presence", *ROLES)


class HierarchicalPatentClassifier:
    """Use PatentFeatureExtractor TF-IDF outputs and labels in the same row order"""

    def __init__(self, *, C=None, class_weight=None):
        """Accept per-target mappings keyed by ai_presence or a role name

        Missing entries default to C=1 and uniform class weights
        """
        self.C = {} if C is None else C
        self.class_weight = {} if class_weight is None else class_weight

    def fit(self, tfidf, labels):
        """Fit the classifiers using the supplied training rows"""
        check_consistent_length(tfidf, labels)
        features = tfidf.tocsr()
        has_ai = labels["status"].eq("labeled").to_numpy()
        models = {"ai_presence": self._fit_binary("ai_presence", features, has_ai)}
        role_features = features[has_ai]
        for role in ROLES:
            models[role] = self._fit_binary(
                role, role_features, labels[role].to_numpy()[has_ai]
            )
        self.models_ = models
        return self

    def _fit_binary(self, target, features, labels):
        """Fit the logistic regression for an AI status or role target"""
        return LogisticRegression(
            C=self.C.get(target, 1.0),
            class_weight=self.class_weight.get(target),
            solver="lbfgs",
            max_iter=1000,
        ).fit(features, labels)

    def predict_proba(self, tfidf):
        """Return AI presence and conditional role scores for every row"""
        if not hasattr(self, "models_"):
            raise NotFittedError("Fit the classifier before predicting")
        features = tfidf.tocsr()
        return pd.DataFrame(
            {target: self.models_[target].predict_proba(features)[:, 1] for target in TARGETS}
        )

    def predict(self, tfidf, *, thresholds=None):
        """Return boolean no_ai, role, and context_only columns in row order

        Thresholds are keyed by target and default to 0.5
        """
        return self.labels_from_proba(self.predict_proba(tfidf), thresholds)

    @staticmethod
    def labels_from_proba(scores, thresholds=None):
        """Apply the hierarchy to previously computed probability scores"""
        thresholds = {} if thresholds is None else thresholds
        has_ai = scores["ai_presence"] >= thresholds.get("ai_presence", 0.5)

        predictions = pd.DataFrame({"no_ai": ~has_ai})
        for role in ROLES:
            predictions[role] = has_ai & (scores[role] >= thresholds.get(role, 0.5))
        predictions["context_only"] = has_ai & ~predictions[list(ROLES)].any(axis=1)
        return predictions
