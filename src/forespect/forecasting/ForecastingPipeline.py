import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Tuple, Union

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler

from forespect.data_processing.DataLoader import TSFHandler

warnings.filterwarnings("ignore")


@dataclass
class TimingResult:
    approach: str
    time_to_error_detection: float
    error_detected: bool
    error_location: str
    pipeline_completed: bool = False


class SimpleForecaster:
    """
    Forecast for test/forecast horizon based on YAML Config file.
    """

    def __init__(self, method: str = "LINEAR_REGRESSION"):
        self.method = method.upper()
        self.models = {}

    def _normalize_input(self, data: Any) -> np.ndarray:
        """
        Normalize input so the rest of the pipeline always receives
        either:
        - 1D array (univariate)
        - 2D array (multivariate: [n_series, n_timepoints])
        """

        if isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.number):
            return data

        if isinstance(data, (list, np.ndarray)) and all(
            isinstance(x, (list, np.ndarray)) for x in data
        ):
            try:
                # Stack if all inner arrays have the same length
                data = np.stack([np.asarray(x, dtype=float) for x in data], axis=0)
            except ValueError:
                # Ragged inner lengths - pad with NaN
                max_len = max(len(x) for x in data)
                arr = np.full((len(data), max_len), np.nan, dtype=float)
                for i, x in enumerate(data):
                    arr[i, : len(x)] = x
                data = arr
            return data

        if isinstance(data, list):
            return np.asarray(data, dtype=float)

        raise ValueError(f"Unsupported input format for data: {type(data)}")

    def fit_predict(
        self,
        data: np.ndarray,
        forecast_steps: int = 10,
        is_MULTIVARIATE: bool = False,
        normalize_data=True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit model and generate forecasts
        """

        # Validate forecast_steps
        if forecast_steps <= 0:
            raise ValueError(f"Forecast steps must be positive, got {forecast_steps}")
        if normalize_data:
            data = self._normalize_input(data)

        if self.method == "ARIMA":
            return self._forecast_with_arima(data, forecast_steps, is_MULTIVARIATE)

        elif self.method == "VECTOR_AUTOREGRESSIVE":
            return self._forecast_with_var(data, forecast_steps, is_MULTIVARIATE)

        elif self.method in ["NEURAL_NETWORK", "RANDOM_FOREST", "ENSEMBLE"]:
            return self._forecast_with_ml(data, forecast_steps, is_MULTIVARIATE)

        elif self.method == "LINEAR_REGRESSION":
            return self._forecast_with_linear_regression(
                data, forecast_steps, is_MULTIVARIATE
            )

        else:
            raise ValueError(f"Unsupported forecasting method: {self.method}")

    def _forecast_with_arima(
        self, data: np.ndarray, forecast_steps: int, is_MULTIVARIATE: bool
    ) -> Tuple[np.ndarray, np.ndarray]:

        if data.ndim == 2 and is_MULTIVARIATE and data.shape[0] > 1:
            raise ValueError(
                f"ARIMA model cannot handle MULTIVARIATE data. Got {data.shape[0]} series. Use UNIVARIATE data or a MULTIVARIATE method like VECTOR_AUTOREGRESSIVE."
            )

        if data.ndim == 2:
            if data.shape[0] == 1:
                # Single series in 2D format
                series = data[0, :]
            else:
                # Multiple series but treating as UNIVARIATE - use first series only
                series = data[0, :]
                print(
                    f"Warning: ARIMA selected first series out of {data.shape[0]} available series"
                )
        else:
            series = data

        return self._fit_UNIVARIATE_model(series, forecast_steps)

    def _forecast_with_var(
        self, data: np.ndarray, forecast_steps: int, is_MULTIVARIATE: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        if data.ndim == 1 or (data.ndim == 2 and data.shape[0] == 1):
            raise ValueError(
                f"VECTOR_AUTOREGRESSIVE requires MULTIVARIATE data with at least 2 series. Got {1 if data.ndim == 1 else data.shape[0]} series."
            )

        if not is_MULTIVARIATE:
            raise ValueError(
                "VECTOR_AUTOREGRESSIVE method specified but series type is not MULTIVARIATE"
            )

        # Require at least 2 series for VAR
        if data.shape[0] < 2:
            raise ValueError(
                f"VECTOR_AUTOREGRESSIVE requires at least 2 time series, got {data.shape[0]}"
            )

        # Check for minimum data length (VAR needs more data than UNIVARIATE methods)
        min_length = data.shape[1]
        if min_length < 10:
            raise ValueError(
                f"VECTOR_AUTOREGRESSIVE requires at least 10 time points per series, got {min_length}"
            )

        return self._fit_MULTIVARIATE_model(data, forecast_steps)

    def _forecast_with_ml(
        self, data: np.ndarray, forecast_steps: int, is_MULTIVARIATE: bool
    ) -> Tuple[np.ndarray, np.ndarray]:

        total_points = data.size
        if total_points < 5:
            raise ValueError(
                f"{self.method} requires at least 5 data points, got {total_points}"
            )

        if is_MULTIVARIATE and data.ndim == 2 and data.shape[0] > 1:
            return self._fit_MULTIVARIATE_model(data, forecast_steps)
        else:
            # Treat as UNIVARIATE
            if data.ndim == 2:
                series = data[0, :] if data.shape[0] > 0 else data.flatten()
            else:
                series = data
            return self._fit_UNIVARIATE_model(series, forecast_steps)

    def _forecast_with_linear_regression(
        self, data: np.ndarray, forecast_steps: int, is_MULTIVARIATE: bool
    ) -> Tuple[np.ndarray, np.ndarray]:

        if data.size < 2:
            raise ValueError("LINEAR_REGRESSION requires at least 2 data points")

        if is_MULTIVARIATE and data.ndim == 2 and data.shape[0] > 1:
            return self._fit_MULTIVARIATE_model(data, forecast_steps)
        else:
            # UNIVARIATE case
            if data.ndim == 2:
                series = data[0, :] if data.shape[0] > 0 else data.flatten()
            else:
                series = data
            return self._fit_UNIVARIATE_model(series, forecast_steps)

    def _fit_UNIVARIATE_model(
        self, series: np.ndarray, forecast_steps: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fit model for single time series"""

        series = np.asarray(series, dtype=float)

        # Remove leading/trailing NaN (due to ragged padding)
        valid_mask = ~np.isnan(series)
        if not np.any(valid_mask):
            raise ValueError("Cannot forecast: all values are NaN")

        start_idx, end_idx = np.where(valid_mask)[0][[0, -1]]
        series = series[start_idx : end_idx + 1]

        # Impute any internal NaNs (forward fill, then back fill if needed)
        if np.any(np.isnan(series)):
            series = (
                pd.Series(series)
                .fillna(method="ffill")
                .fillna(method="bfill")
                .to_numpy()
            )

        # Re-check after cleaning
        if len(series) == 0:
            raise ValueError("Cannot forecast empty time series after cleaning")
        if np.all(np.isnan(series)):
            raise ValueError("Cannot forecast time series with all NaN values")
        if np.any(np.isinf(series)):
            raise ValueError("Cannot forecast time series with infinite values")

        # Handle very short series
        if len(series) < 3:
            last_value = series[-1] if len(series) > 0 else 0
            if np.isnan(last_value) or np.isinf(last_value):
                raise ValueError("Cannot forecast: last value is NaN or infinite")
            forecasts = np.full(forecast_steps, last_value)
            lower_bound = forecasts * 0.95
            upper_bound = forecasts * 1.05
            return forecasts, np.column_stack([lower_bound, upper_bound])

        # Prepare time-based features
        X = np.arange(len(series)).reshape(-1, 1)
        y = series

        # Model selection
        if self.method == "ARIMA":
            from sklearn.linear_model import LinearRegression

            model = LinearRegression()
        elif self.method == "LINEAR_REGRESSION":
            from sklearn.linear_model import LinearRegression

            model = LinearRegression()
        else:  # ML methods
            from sklearn.ensemble import RandomForestRegressor

            model = RandomForestRegressor(n_estimators=10, random_state=42)

        # Fit model
        model.fit(X, y)

        # Forecast
        future_X = np.arange(len(series), len(series) + forecast_steps).reshape(-1, 1)
        forecasts = model.predict(future_X)

        # Confidence intervals
        predictions = model.predict(X)
        residuals = y - predictions
        std_error = np.std(residuals) if len(residuals) > 1 else 0.1
        if np.isnan(std_error) or std_error <= 0:
            std_error = 0.1

        lower_bound = forecasts - 1.96 * std_error
        upper_bound = forecasts + 1.96 * std_error

        return forecasts, np.column_stack([lower_bound, upper_bound])

    def _fit_MULTIVARIATE_model(
        self, data: np.ndarray, forecast_steps: int
    ) -> Tuple[np.ndarray, np.ndarray]:

        n_series, n_timepoints = data.shape

        # Validate MULTIVARIATE data
        if n_series < 2:
            raise ValueError(
                f"MULTIVARIATE forecasting requires at least 2 series, got {n_series}"
            )

        if n_timepoints < 5:
            raise ValueError(
                f"MULTIVARIATE forecasting requires at least 5 time points, got {n_timepoints}"
            )

        # Check for data quality issues
        if np.any(np.isnan(data)) or np.any(np.isinf(data)):
            raise ValueError("MULTIVARIATE data contains NaN or infinite values")

        # For simplicity, forecasting each series independently in this work
        # (A real VAR model would model cross-series dependencies)
        all_forecasts = []
        all_confidence_intervals = []

        for i in range(n_series):
            try:
                series = data[i, :]
                forecasts, conf_int = self._fit_UNIVARIATE_model(series, forecast_steps)
                all_forecasts.append(forecasts)
                all_confidence_intervals.append(conf_int)
            except Exception as e:
                raise ValueError(f"Failed to forecast series {i}: {str(e)}")

        return np.array(all_forecasts), np.array(all_confidence_intervals)


class ForecastingPipeline:
    """Complete forecasting pipeline that processes YAML configs and runs forecasts"""

    def __init__(self):
        self.validator = None  # Placeholder for validator if needed

    def load_data(self, yaml_path: Path, config: dict, all_variables: bool = True):
        """Load and extract time series data based on configuration"""

        if "yaml_files_with_error" in str(yaml_path):
            unwanted_parts = [
                "_business_logic",
                "_data_inconsistency",
                "_structural",
                "_semantic",
            ]
            clean_path = str(yaml_path)
            for part in unwanted_parts:
                clean_path = clean_path.replace(part, "")
            raw_data_path = Path(
                clean_path.replace("yaml_files_with_error", "raw_data").replace(
                    ".yaml", ".tsf"
                )
            )
        else:
            raw_data_path = Path(
                str(yaml_path)
                .replace("yaml_files_wo_error", "raw_data")
                .replace(".yaml", ".tsf")
            )

        # Load data using TSFHandler
        data_handler = TSFHandler()
        info = data_handler.convert_tsf_to_dataframe(raw_data_path)
        variables = config.get("TimeSeriesProfile", {}).get("variables", [])

        if not all_variables and len(variables) > 0:
            # Select single variable randomly
            selected_idx = np.random.choice(len(variables))
            variable = variables[selected_idx]
            variable_name = variable.get("name")

            # Extract single series
            mask = info["data"]["series_name"] == variable_name
            selected_series = info["data"]["series_value"][mask]

            if len(selected_series) > 0:
                # Extract the actual array from the first (and only) match
                raw_series = selected_series.iloc[0]

                # Handle different types of series data
                try:
                    if hasattr(raw_series, "values"):
                        # pandas Series or NumpyExtensionArray
                        historical_raw_data = np.array(raw_series.values, dtype=float)
                    elif hasattr(raw_series, "__array__"):
                        # numpy array or array-like
                        historical_raw_data = np.asarray(raw_series, dtype=float)
                    elif isinstance(raw_series, (list, tuple)):
                        # Python sequence
                        historical_raw_data = np.array(raw_series, dtype=float)
                    else:
                        # Single value or complex type
                        try:
                            historical_raw_data = np.array([float(raw_series)])
                        except (TypeError, ValueError):
                            if hasattr(raw_series, "values"):
                                historical_raw_data = np.array(
                                    [float(raw_series.values)]
                                )
                            else:
                                historical_raw_data = np.array([float(str(raw_series))])

                except Exception as e:
                    print(f"Warning: Could not convert selected series: {e}")
                    print(f"Series type: {type(raw_series)}")
                    historical_raw_data = np.array([0.0])  # Default value
            else:
                raise ValueError(f"Variable '{variable_name}' not found in data")
        else:
            all_series_data = info["data"]["series_value"]

            # Convert each series to numpy array and stack them
            series_arrays = []
            for series in all_series_data:
                try:
                    # Handle different types of series data
                    if hasattr(series, "values"):
                        # pandas Series or similar
                        series_array = np.array(series.values, dtype=float)
                    elif hasattr(series, "__array__"):
                        # numpy array or array-like
                        series_array = np.array(series, dtype=float)
                    elif isinstance(series, (list, tuple)):
                        # Python list/tuple
                        series_array = np.array(series, dtype=float)
                    else:
                        # Single value - convert to array
                        # Handle NumpyExtensionArray or other complex types
                        try:
                            # Try direct conversion first
                            series_array = np.array([float(series)])
                        except (TypeError, ValueError):
                            # If direct conversion fails, try extracting values
                            if hasattr(series, "values"):
                                series_array = np.array([float(series.values)])
                            elif hasattr(series, "__iter__"):
                                # Try to iterate and convert
                                series_array = np.array([float(x) for x in series])
                            else:

                                series_array = np.array([float(str(series))])

                    series_arrays.append(series_array)

                except Exception as e:
                    print(f"Warning: Could not convert series to array: {e}")
                    print(f"Series type: {type(series)}")
                    print(f"Series value: {series}")
                    series_arrays.append(np.array([0.0]))  # Default value

            # Stack into 2D array (n_series x n_timepoints)
            historical_raw_data = np.array(series_arrays, dtype=object)

            # Convert to consistent 2D array if all series have same length
            try:
                # Check if all series have the same length
                lengths = [len(s) for s in series_arrays]
                if len(set(lengths)) == 1:
                    # All same length - can create proper 2D array
                    historical_raw_data = np.vstack(series_arrays)
                else:
                    # Different lengths - keep as object array
                    historical_raw_data = np.array(series_arrays, dtype=object)
            except Exception:
                # Fallback to object array
                historical_raw_data = np.array(series_arrays, dtype=object)

        # Get series type from info
        series_type = info.get("series_type", "UNIVARIATE").lower()

        return historical_raw_data, series_type, variables

    def preprocess_time_series(self, data: Union[np.ndarray, object]) -> np.ndarray:
        """
        Preprocess time series data - handles both single series and multiple series
        """

        if isinstance(data, np.ndarray) and data.dtype == object:
            # Handle object array (multiple series with potentially different lengths)
            processed_series = []

            for series in data:
                processed = self._preprocess_single_series(series)
                processed_series.append(processed)

            return np.array(processed_series, dtype=object)

        elif data.ndim == 1:
            # Single series
            return self._preprocess_single_series(data)

        elif data.ndim == 2:
            # Multiple series of same length
            processed_series = []
            for i in range(data.shape[0]):
                processed = self._preprocess_single_series(data[i, :])
                processed_series.append(processed)

            return np.vstack(processed_series)

        else:
            raise ValueError(
                f"Unsupported data format: {type(data)}, shape: {getattr(data, 'shape', 'no shape')}"
            )

    def _preprocess_single_series(self, series: np.ndarray) -> np.ndarray:
        """
        Preprocessing for a single time series
        """

        try:
            # Handle different input types
            if hasattr(series, "values"):
                # pandas Series or similar
                series = np.array(series.values, dtype=float)
            elif hasattr(series, "__array__"):
                # numpy array or array-like
                series = np.asarray(series, dtype=float)
            elif isinstance(series, (list, tuple)):
                # Python sequence
                series = np.array(series, dtype=float)
            else:
                # Single value or unknown type
                try:
                    series = np.array([float(series)])
                except (TypeError, ValueError):
                    # Handle complex types like NumpyExtensionArray
                    if hasattr(series, "values"):
                        series = np.array([float(series.values)])
                    else:
                        series = np.array([float(str(series))])

        except Exception as e:
            print(f"Warning: Could not convert series in preprocessing: {e}")
            print(f"Series type: {type(series)}")
            # Return a default single-point series
            series = np.array([0.0])

        # Skip further processing if series is too short
        if len(series) <= 1:
            return series

        # Outlier Detection and Treatment (computationally intensive for large series)
        # Using IQR method - requires sorting and quantile calculations
        q75, q25 = np.percentile(series, [75, 25])
        iqr = q75 - q25
        lower_bound = q25 - 1.5 * iqr
        upper_bound = q75 + 1.5 * iqr

        # Finding outliers and replacing with median
        outlier_mask = (series < lower_bound) | (series > upper_bound)
        if np.any(outlier_mask):
            median_val = (
                np.median(series[~outlier_mask])
                if np.any(~outlier_mask)
                else np.median(series)
            )
            series[outlier_mask] = median_val

        # Missing Value Handling (multiple imputation strategies)
        nan_mask = np.isnan(series)
        if np.any(nan_mask):
            # Forward fill followed by backward fill for time series
            series_filled = series.copy()

            # Forward fill
            last_valid = None
            for i in range(len(series_filled)):
                if not np.isnan(series_filled[i]):
                    last_valid = series_filled[i]
                elif last_valid is not None:
                    series_filled[i] = last_valid

            # Backward fill for remaining NaNs at the beginning
            last_valid = None
            for i in range(len(series_filled) - 1, -1, -1):
                if not np.isnan(series_filled[i]):
                    last_valid = series_filled[i]
                elif last_valid is not None:
                    series_filled[i] = last_valid

            # Final fallback to median if still NaNs
            remaining_nans = np.isnan(series_filled)
            if np.any(remaining_nans):
                median_val = (
                    np.nanmedian(series) if not np.all(np.isnan(series)) else 0.0
                )
                series_filled[remaining_nans] = median_val

            series = series_filled

        # Trend Detection and Detrending (if series is long enough)
        if len(series) >= 10:
            # Linear detrending using least squares (matrix operations)
            x = np.arange(len(series))
            # Fit linear trend using normal equation (computationally intensive)
            X = np.vstack([x, np.ones(len(x))]).T
            try:
                coeffs = np.linalg.lstsq(X, series, rcond=None)[0]
                trend = coeffs[0] * x + coeffs[1]
                # Store original series and detrended for potential use
                series_detrended = series - trend

                # Use detrended if it reduces variance significantly
                if np.var(series_detrended) < 0.8 * np.var(series):
                    series = series_detrended
            except np.linalg.LinAlgError:
                pass  # Keep original series if detrending fails

        # Seasonal Pattern Detection (for longer series)
        if len(series) >= 24:  # Need reasonable length for seasonal analysis
            # Simple seasonal decomposition using moving averages
            # Test for common seasonal periods
            seasonal_periods = [12, 24, 7, 4] if len(series) >= 48 else [7, 4]

            for period in seasonal_periods:
                if len(series) >= 2 * period:
                    # Calculate seasonal indices using centered moving average
                    try:
                        # Centered moving average (computationally intensive)
                        half_period = period // 2
                        centered_ma = np.full(len(series), np.nan)

                        for i in range(half_period, len(series) - half_period):
                            if period % 2 == 0:
                                # Even period - average of two moving averages
                                ma1 = np.mean(series[i - half_period : i + half_period])
                                ma2 = np.mean(
                                    series[i - half_period + 1 : i + half_period + 1]
                                )
                                centered_ma[i] = (ma1 + ma2) / 2
                            else:
                                # Odd period
                                centered_ma[i] = np.mean(
                                    series[i - half_period : i + half_period + 1]
                                )

                        # Calculate seasonal-irregular component
                        seasonal_irregular = series / (
                            centered_ma + 1e-8
                        )  # Avoid division by zero
                        seasonal_irregular = np.nan_to_num(seasonal_irregular, nan=1.0)

                        # Extract seasonal pattern (average by season)
                        seasonal_pattern = np.full(period, 1.0)
                        valid_mask = ~np.isnan(seasonal_irregular)

                        if np.any(valid_mask):
                            for j in range(period):
                                season_indices = np.arange(
                                    j, len(seasonal_irregular), period
                                )
                                season_values = seasonal_irregular[season_indices]
                                valid_season_values = season_values[
                                    ~np.isnan(season_values)
                                ]
                                if len(valid_season_values) > 0:
                                    seasonal_pattern[j] = np.mean(valid_season_values)

                        # Test if seasonal pattern is significant (coefficient of variation)
                        if (
                            np.std(seasonal_pattern)
                            / (np.mean(seasonal_pattern) + 1e-8)
                            > 0.1
                        ):
                            # Apply seasonal adjustment
                            extended_pattern = np.tile(
                                seasonal_pattern, len(series) // period + 1
                            )[: len(series)]
                            series = series / (extended_pattern + 1e-8)
                            break  # Use first significant seasonal pattern found

                    except Exception:
                        continue  # Try next period if current fails

        # Noise Reduction using Moving Average Smoothing (for volatile series)
        if len(series) >= 5:
            # Calculate volatility (rolling standard deviation)
            window_size = min(5, len(series) // 3)
            rolling_std = np.full(len(series), np.nan)

            for i in range(window_size - 1, len(series)):
                rolling_std[i] = np.std(series[i - window_size + 1 : i + 1])

            # Apply smoothing if series is highly volatile
            mean_volatility = np.nanmean(rolling_std)
            if mean_volatility > np.std(series) * 0.5:  # High volatility threshold
                # Apply exponential smoothing
                alpha = 0.3  # Smoothing parameter
                smoothed = series.copy()
                smoothed[0] = series[0]

                for i in range(1, len(series)):
                    smoothed[i] = alpha * series[i] + (1 - alpha) * smoothed[i - 1]

                series = smoothed

        # Standardization (Z-score normalization)
        if len(series) > 1 and np.std(series) > 1e-8:
            try:
                scaler = StandardScaler()
                series = scaler.fit_transform(series.reshape(-1, 1)).flatten()
            except Exception as e:
                print(f"Warning: Could not standardize series: {e}")
                # Manual standardization as fallback
                mean_val = np.mean(series)
                std_val = np.std(series)
                if std_val > 1e-8:
                    series = (series - mean_val) / std_val

        # Data Quality Assessment (final validation)
        # Check for remaining issues that might affect forecasting
        if np.any(np.isinf(series)):
            # Replace infinite values with extreme but finite values
            series[np.isinf(series) & (series > 0)] = np.finfo(np.float64).max / 1e6
            series[np.isinf(series) & (series < 0)] = np.finfo(np.float64).min / 1e6

        # Ensure series has reasonable range for numerical stability
        if np.max(np.abs(series)) > 1e6:
            series = series / (np.max(np.abs(series)) / 100)

        return series

    def run_without_validation(self, yaml_path: Path) -> TimingResult:
        """Run pipeline without upfront validation - errors caught at runtime"""
        start_time = time.time()

        try:
            # Load configuration
            with open(yaml_path, "r") as f:
                config = yaml.safe_load(f)

            variables = config.get("TimeSeriesProfile", {}).get("variables", [])
            process_all_variables = len(variables) > 1

            historical_raw_data, series_type, variables_from_data = self.load_data(
                yaml_path, config, process_all_variables
            )

            historical_processed_data = self.preprocess_time_series(historical_raw_data)

            is_MULTIVARIATE = (
                series_type == "MULTIVARIATE"
                and historical_raw_data.ndim == 2
                and historical_raw_data.shape[0] > 1
            )

            method = config["ForecastingModel"]["method"]
            forecaster = SimpleForecaster(method)

            if (
                isinstance(historical_processed_data, np.ndarray)
                and historical_processed_data.dtype == object
            ):
                # Process first series only for simplicity or debugging
                # first_series = historical_processed_data[0]

                if variables != variables_from_data:
                    return TimingResult(
                        approach="without_validation",
                        time_to_error_detection=time.time() - start_time,
                        error_detected=True,
                        error_location="runtime_exception",
                        pipeline_completed=False,
                    )
                delta = pd.to_datetime(variables[0]["endDate"]) - pd.to_datetime(
                    (variables[0]["startDate"])
                )

                forecasts, confidence_intervals = forecaster.fit_predict(
                    historical_raw_data, delta.days, is_MULTIVARIATE
                )
            else:
                forecasts, confidence_intervals = forecaster.fit_predict(
                    historical_processed_data, 10, is_MULTIVARIATE
                )

            print("Pipeline completed successfully!")
            print(f"Forecasts shape: {forecasts.shape}")
            print(f"Confidence intervals shape: {confidence_intervals.shape}")

        except Exception as e:
            print(f"Pipeline failed with error: {str(e)}")
            return TimingResult(
                approach="without_approach",
                time_to_error_detection=time.time() - start_time,
                error_detected=True,
                error_location="runtime_exception",
                pipeline_completed=False,
            )

        return TimingResult(
            approach="without_approach",
            time_to_error_detection=0,
            error_detected=False,
            error_location="none",
            pipeline_completed=True,
        )
