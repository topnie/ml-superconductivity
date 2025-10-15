from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import PolynomialFeatures
from sklearn.feature_selection import f_regression
import pandas
import numpy as np

class TopFPolyTransformer(BaseEstimator, TransformerMixin):
    """
    Select top-k features by F-statistic, expand them with polynomial features (degree),
    rank expanded features by Pearson correlation with the target and keep the top-m features.

    Requirements:
    - fit(X, y): X should be a pandas.DataFrame.
    - transform(X): accepts DataFrame or numpy array (if numpy, it is converted to DataFrame using
      columns seen during fit).
    - get_feature_names_out(): returns the names of the expanded features (suitable for tracking
      features if the pipeline converts DataFrame -> ndarray).
    """
    def __init__(self, k=50, m=100, degree=2, include_bias=False, random_state=42):
        self.k = k
        self.m = m
        self.degree = degree
        self.include_bias = include_bias
        self.random_state = random_state

    def fit(self, X, y):
        if not isinstance(X, pandas.DataFrame):
            raise ValueError("TopFPolyTransformer.fit expects X to be a pandas.DataFrame with column names.")
        self.input_columns_ = X.columns.tolist()

        F, _ = f_regression(X, y)
        F_series = pandas.Series(F, index=X.columns).sort_values(ascending=False)
        self.F_series = F_series
        self.top_features_ = F_series.head(min(self.k, len(F))).index.tolist()

        # Fit polynomial expansion on top features
        self.poly_ = PolynomialFeatures(degree=self.degree, include_bias=self.include_bias)
        X_top = X[self.top_features_]
        self.poly_.fit(X_top)

        # Build expanded feature names and ranking by Pearson r
        poly_feature_names = self.poly_.get_feature_names_out(self.top_features_)
        X_poly = self.poly_.transform(X_top)

        # Identify indices of new polynomial features (exclude original features)
        original_features_set = set(self.top_features_)
        new_feature_indices = [i for i, name in enumerate(poly_feature_names) if name not in original_features_set]

        X_poly_new = X_poly[:, new_feature_indices]
        y_centered = y - np.mean(y)
        X_centered = X_poly_new - X_poly_new.mean(axis=0)
        pearson_rs = np.abs((X_centered.T @ y_centered) / (np.linalg.norm(X_centered, axis=0) * np.linalg.norm(y_centered)))

        # Rank the new polynomial features and select the top m (or fewer if not enough)
        top_new_indices_sub = np.array(pearson_rs).argsort()[::-1][:min(self.m, len(pearson_rs))]
        top_poly_indices = [new_feature_indices[i] for i in top_new_indices_sub]
        self.top_poly_features_ = [poly_feature_names[i] for i in top_poly_indices]
        self.poly_feature_indices_ = {name: i for i, name in enumerate(self.poly_.get_feature_names_out(self.top_features_))}
        self.selected_indices_ = [self.poly_feature_indices_[name] for name in self.top_poly_features_]

        return self

    def transform(self, X):

        if isinstance(X, pandas.DataFrame):
            X_top = X[self.top_features_].values
            X_orig = X.values
        else:
            if not hasattr(self, "input_columns_"):
                raise ValueError("Transformer not fitted or cannot infer column names for numpy input.")
            X = pandas.DataFrame(X, columns=self.input_columns_)
            X_top = X[self.top_features_].values
            X_orig = X.values

        # Transform top features with polynomial expansion
        X_poly = self.poly_.transform(X_top)
        X_poly_top = X_poly[:, self.selected_indices_]
        X_transformed = np.hstack([X_orig, X_poly_top])

        if isinstance(X, pandas.DataFrame):
            X_transformed = pandas.DataFrame(
                X_transformed,
                columns=list(X.columns) + self.top_poly_features_
            )

        self.feature_names_ = list(X_transformed.columns) if isinstance(X_transformed, pandas.DataFrame) else self.input_columns_ + self.top_poly_features_

        return X_transformed

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)