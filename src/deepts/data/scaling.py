"""Per-series scaling for electricity consumption data."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class PerSeriesScaler:
    """Standardize each time series independently."""

    def __init__(self) -> None:
        self._scaler = StandardScaler()
        self._columns: pd.Index | None = None

    def fit(self, data: pd.DataFrame) -> "PerSeriesScaler":
        """Fit scaling statistics on training data."""
        self._validate_data(data)

        self._scaler.fit(data)
        self._columns = data.columns.copy()

        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted statistics."""
        self._validate_fitted(data)

        values = self._scaler.transform(data)

        return pd.DataFrame(
            values,
            index=data.index,
            columns=data.columns,
        )

    def inverse_transform(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """Restore values to their original scale."""
        self._validate_fitted(data)

        values = self._scaler.inverse_transform(data)

        return pd.DataFrame(
            values,
            index=data.index,
            columns=data.columns,
        )

    def fit_transform(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """Fit and transform training data."""
        return self.fit(data).transform(data)

    @staticmethod
    def _validate_data(data: pd.DataFrame) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Data must be a DataFrame.")

        if data.empty:
            raise ValueError("Data must not be empty.")

        if data.columns.has_duplicates:
            raise ValueError("Series names must be unique.")

        if not np.isfinite(data.to_numpy()).all():
            raise ValueError("Data must contain finite values.")

    def _validate_fitted(self, data: pd.DataFrame) -> None:
        if self._columns is None:
            raise RuntimeError("Scaler has not been fitted.")

        self._validate_data(data)

        if not data.columns.equals(self._columns):
            raise ValueError(
                "Series columns must match the fitted columns."
            )
