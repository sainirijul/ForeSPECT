from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml
from dateutil.relativedelta import relativedelta

from forespect.data_processing.DataLoader import TSFHandler


def convert_numpy_types(obj):
    """Recursively convert numpy types to native Python types for YAML serialization"""
    if isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    else:
        return obj


class YAMLMapper:
    """To generate YAML files from TSF datasets using metamodel classes
    and perform error injection.
    """

    def __init__(self, data_handler):
        self.data_handler = data_handler
        self.dataset_configs: Dict[str, Dict[str, Any]] = {}
        self.mapping_metrics = {
            "Variable": {"total_attrs": 0, "mapped_attrs": 0, "hardcoded_attrs": 0},
            "TimeSeriesProfile": {
                "total_attrs": 0,
                "mapped_attrs": 0,
                "hardcoded_attrs": 0,
            },
            "ForecastingModel": {
                "total_attrs": 0,
                "mapped_attrs": 0,
                "hardcoded_attrs": 0,
            },
            "Scenario": {"total_attrs": 0, "mapped_attrs": 0, "hardcoded_attrs": 0},
        }
        self.injected_errors: List[Dict] = []

    def register_dataset(self, tsf_path: Path):
        """Load TSF dataset and store metadata"""
        dataset_name = tsf_path.stem
        info = self.data_handler.convert_tsf_to_dataframe(tsf_path)
        if not info["forecast_horizon"]:
            info["forecast_horizon"] == "DAILY"
        recommended_model = self._recommend_model(info["series_type"])
        self.dataset_configs[dataset_name] = {
            "data": info["data"],
            "series_type": info["series_type"],
            "frequency": (info["frequency"] or "YEARLY").upper(),
            "forecast_horizon": info["forecast_horizon"],
            "description": info.get("description", ""),
            "source": info.get("source", ""),
            "recommended_model": recommended_model,
        }

    def _recommend_model(self, series_type: str):
        if series_type and series_type.lower() == "univariate":
            return "ARIMA"
        elif series_type and series_type.lower() == "multivariate":
            return "NEURAL_NETWORK"
        return "ENSEMBLE"

    def generate_yaml_files(self, output_dir: Path):
        output_dir.mkdir(parents=True, exist_ok=True)
        for dataset_name, config_info in self.dataset_configs.items():
            yaml_obj = self._create_base_config(dataset_name, config_info)
            yaml_obj = convert_numpy_types(yaml_obj)
            yaml_file = output_dir / f"{dataset_name}.yaml"
            with yaml_file.open("w") as f:
                yaml.safe_dump(yaml_obj, f, sort_keys=False)

    def generate_error_yaml_files(
        self,
        output_dir: Path,
        error_types: List[str] = [
            "structural",
            "semantic",
            "business_logic",
            "data_inconsistency",
        ],
    ):
        """Generate YAML files with errors"""
        output_dir.mkdir(parents=True, exist_ok=True)
        self.injected_errors.clear()

        for dataset_name, config_info in self.dataset_configs.items():
            base_yaml = self._create_base_config(dataset_name, config_info)

            for error_type in error_types:
                error_yaml = deepcopy(base_yaml)
                injected_error_info = None

                if error_type == "structural":
                    error_yaml, injected_error_info = self._inject_structural_error(
                        error_yaml, dataset_name
                    )
                elif error_type == "semantic":
                    error_yaml, injected_error_info = self._inject_semantic_error(
                        error_yaml, dataset_name
                    )
                elif error_type == "business_logic":
                    error_yaml, injected_error_info = self._inject_business_logic_error(
                        error_yaml, dataset_name
                    )
                elif error_type == "data_inconsistency":
                    error_yaml, injected_error_info = (
                        self._inject_data_inconsistency_error(error_yaml, dataset_name)
                    )

                if injected_error_info:
                    injected_error_info["file"] = f"{dataset_name}_{error_type}.yaml"
                    self.injected_errors.append(injected_error_info)

                error_yaml = convert_numpy_types(error_yaml)
                yaml_file = output_dir / f"{dataset_name}_{error_type}.yaml"
                with yaml_file.open("w") as f:
                    yaml.safe_dump(error_yaml, f, sort_keys=False)

    def _create_base_config(
        self, dataset_name: str, config_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create YAML object following Variable + Profile design with mapping tracking"""
        df: pd.DataFrame = config_info["data"]
        frequency = (config_info.get("frequency") or "YEARLY").upper()
        variables = []

        # Track MAPPING metrics
        self._track_mapping_metrics()

        # iterate rows: each row corresponds to one variable/series
        for idx, row in df.iterrows():
            # unique id per variable (use series_name if present)
            series_name = row.get("series_name") or f"{dataset_name}_var{idx}"
            var_id = f"{dataset_name}__{series_name}"

            # extract series values and normalize to pandas Series
            raw_vals = row.get("series_value")
            s = self._to_series(raw_vals)

            # infer data type
            data_type = self._infer_data_type(s)

            # compute start timestamp using 'start_timestamp' column, if not available then None
            raw_start = row.get("start_timestamp", None)
            start_dt = self._to_datetime(raw_start) if raw_start is not None else None

            # if no explicit start timestamp then try dataset-level min of starts
            if start_dt is None:
                start_dt = self._dataset_min_start(df)

            # compute end date based on frequency and number of points
            n_points = len(s)
            end_dt = self._compute_end_date(start_dt, n_points, frequency)

            # compute gaps and quality
            has_gaps, gap_pct = self._compute_gaps(s)
            dq_score = (
                round(max(0.0, 1.0 - gap_pct / 100.0), 3) if n_points > 0 else 0.0
            )

            # variable definition with mapping tracking
            variables.append(
                {
                    "id": var_id,  # mapped from data
                    "name": series_name,  # mapped from data
                    "role": "TARGET",  # HARDCODED
                    "dataType": data_type,  # mapped from data analysis
                    "startDate": start_dt.isoformat() + "Z",  # mapped from data
                    "endDate": end_dt.isoformat() + "Z",  # mapped from data
                    "hasGaps": bool(has_gaps),  # mapped from data analysis
                    "gapPercentage": float(
                        round(gap_pct, 3)
                    ),  # mapped from data analysis
                    "dataQualityScore": float(dq_score),  # mapped from data analysis
                }
            )

        # dataset-level dates
        first_start = min([pd.to_datetime(var["startDate"]) for var in variables])
        last_end = max([pd.to_datetime(var["endDate"]) for var in variables])
        horizons = self._create_horizons(
            first_start,
            last_end,
            config_info["forecast_horizon"],
            config_info["frequency"],
        )

        now_date = datetime.now()
        return {
            "TimeSeriesProfile": {
                "id": f"ts-{dataset_name}-001",  # mapped from dataset
                "name": f"{dataset_name.title()} Time Series",  # mapped from dataset
                "description": config_info.get(
                    "description", ""
                ),  # mapped from TSF metadata
                "sourceSystem": config_info.get(
                    "source", ""
                ),  # mapped from TSF metadata
                "granularity": frequency,  # mapped from TSF metadata
                "seriesType": config_info.get(
                    "series_type"
                ),  # mapped from TSF metadata
                "dataLocation": f"src/forespect/validation/case_studies/raw_data/{dataset_name}.tsf",  # mapped from dataset path
                "variables": variables,  # mapped from data analysis
                "createdAt": (now_date - timedelta(days=10)).isoformat()
                + "Z",  # HARDCODED
            },
            "ForecastingModel": {
                "id": f"model-{dataset_name}-001",  # mapped from dataset
                "name": f"{config_info.get('recommended_model')} Model",  # mapped from series analysis
                "method": config_info.get(
                    "recommended_model"
                ),  # mapped from series analysis
                "parameters": (
                    ["auto_arima=True"]
                    if (config_info.get("series_type") or "").lower() == "univariate"
                    else ["layers=3"]
                ),  # mapped based on series type
                "createdAt": (now_date - timedelta(days=5)).isoformat()
                + "Z",  # HARDCODED
            },
            "Scenario": {
                "id": f"scenario-{dataset_name}-001",  # mapped from dataset
                "name": f"{dataset_name.title()} Forecast Scenario",  # mapped from dataset
                "createdAt": (now_date - timedelta(days=10)).isoformat()
                + "Z",  # HARDCODED
                "updatedAt": now_date.isoformat() + "Z",  # HARDCODED
                "horizon": horizons,  # mapped from forecast_horizon and dates
                "confidenceLevel": 0.95,  # HARDCODED
                "baseTimeSeries": f"ts-{dataset_name}-001",  # mapped from dataset reference
                "forecastingModel": f"model-{dataset_name}-001",  # mapped from model reference
                "variables": [
                    v["id"] for v in variables
                ],  # mapped from variable analysis
                "adjustments": [],  # HARDCODED (empty initially)
                "status": "DRAFT",  # HARDCODED
            },
        }

    def _track_mapping_metrics(self):
        """Track which attributes are mapped dynamically vs hardcoded for RQ1 analysis"""
        # Variable attributes analysis
        variable_attrs = {
            "id": "mapped",  # derived from series_name + dataset
            "name": "mapped",  # from series_name or generated
            "role": "hardcoded",  # TARGET
            "dataType": "mapped",  # inferred from data
            "startDate": "mapped",  # from start_timestamp or computed
            "endDate": "mapped",  # computed from start + length + frequency
            "hasGaps": "mapped",  # computed from data analysis
            "gapPercentage": "mapped",  # computed from data analysis
            "dataQualityScore": "mapped",  # computed from gap analysis
        }

        # TimeSeriesProfile attributes analysis
        ts_attrs = {
            "id": "mapped",  # from dataset name
            "name": "mapped",  # from dataset name
            "description": "mapped",  # from TSF metadata
            "sourceSystem": "mapped",  # from TSF metadata
            "granularity": "mapped",  # from TSF frequency
            "dataLocation": "mapped",  # from file path
            "variables": "mapped",  # from data analysis
            "createdAt": "hardcoded",  # fixed timestamp
        }

        # ForecastingModel attributes analysis
        model_attrs = {
            "id": "mapped",  # from dataset name
            "name": "mapped",  # from recommended model
            "method": "mapped",  # from series type analysis
            "parameters": "mapped",  # based on series type
            "createdAt": "hardcoded",  # fixed timestamp
        }

        # Scenario attributes analysis
        scenario_attrs = {
            "id": "mapped",  # from dataset name
            "name": "mapped",  # from dataset name
            "createdAt": "hardcoded",  # fixed timestamp
            "updatedAt": "hardcoded",  # fixed timestamp
            "horizon": "mapped",  # computed from forecast_horizon
            "confidenceLevel": "hardcoded",  # fixed value
            "baseTimeSeries": "mapped",  # reference to TS
            "forecastingModel": "mapped",  # reference to model
            "variables": "mapped",  # from variable analysis
            "adjustments": "hardcoded",  # empty initially
            "status": "hardcoded",  # fixed value
        }

        for class_name, attrs in [
            ("Variable", variable_attrs),
            ("TimeSeriesProfile", ts_attrs),
            ("ForecastingModel", model_attrs),
            ("Scenario", scenario_attrs),
        ]:
            self.mapping_metrics[class_name]["total_attrs"] = len(attrs)
            self.mapping_metrics[class_name]["mapped_attrs"] = sum(
                1 for v in attrs.values() if v == "mapped"
            )
            self.mapping_metrics[class_name]["hardcoded_attrs"] = sum(
                1 for v in attrs.values() if v == "hardcoded"
            )

    def get_mapping_metrics(self) -> Dict[str, Dict[str, Any]]:
        """Get mapping metrics for RQ1 analysis"""
        metrics = deepcopy(self.mapping_metrics)
        for class_name in metrics:
            total = metrics[class_name]["total_attrs"]
            mapped = metrics[class_name]["mapped_attrs"]
            if total > 0:
                metrics[class_name]["mapping_ratio"] = round(mapped / total, 3)
                metrics[class_name][
                    "dynamic_coverage"
                ] = f"{mapped}/{total} ({metrics[class_name]['mapping_ratio']*100:.1f}%)"
        return metrics

    def get_injected_errors(self) -> List[Dict]:
        """Get list of errors that were actually injected"""
        return self.injected_errors

    # -------------------- Helpers --------------------
    def _create_horizons(
        self,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
        forecast_horizon: int,
        frequency: str,
    ):
        """Create training, validation, test horizons automatically"""
        if not forecast_horizon:
            forecast_horizon == "DAILY"
        training_end = end_date - pd.Timedelta(days=max(1, forecast_horizon // 2))
        validation_start = training_end + pd.Timedelta(days=1)
        validation_end = training_end + pd.Timedelta(days=max(1, forecast_horizon // 4))
        test_start = validation_end + pd.Timedelta(days=1)

        return [
            {
                "horizonType": "TRAINING",
                "startDate": start_date.isoformat() + "Z",
                "endDate": training_end.isoformat() + "Z",
            },
            {
                "horizonType": "VALIDATION",
                "startDate": validation_start.isoformat() + "Z",
                "endDate": validation_end.isoformat() + "Z",
            },
            {
                "horizonType": "TEST",
                "startDate": test_start.isoformat() + "Z",
                "endDate": end_date.isoformat() + "Z",
            },
        ]

    def _to_series(self, raw_vals) -> pd.Series:
        """Convert input to pandas Series and coerce missing values to np.nan"""
        if hasattr(raw_vals, "to_numpy"):
            raw_vals = raw_vals.to_numpy()
        s = pd.Series(raw_vals)
        s = s.replace([None, pd.NA, "?", "NaN", "nan", "None", ""], np.nan)
        s = pd.to_numeric(s, errors="coerce")
        return s

    def _to_datetime(self, val) -> datetime:
        """Convert pandas.Timestamp, datetime or ISO string to python datetime"""
        if val is None:
            return None
        if isinstance(val, pd.Timestamp):
            return val.to_pydatetime()
        if isinstance(val, datetime):
            return val
        try:
            return pd.to_datetime(val).to_pydatetime()
        except Exception:
            return None

    def _dataset_min_start(self, df: pd.DataFrame) -> datetime:
        """Get the min start_timestamp in the whole dataframe if individual start missing"""
        if "start_timestamp" in df.columns:
            parsed = pd.to_datetime(df["start_timestamp"], errors="coerce")
            if parsed.notna().any():
                return parsed.min().to_pydatetime()
        return datetime.now()

    def _compute_end_date(
        self, start_dt: datetime, length: int, frequency: str
    ) -> datetime:
        """Compute end date = start_dt + (length-1) * step where step depends on frequency."""
        if start_dt is None:
            return datetime.now()
        if length <= 0:
            return start_dt

        freq = (frequency or "YEARLY").strip().lower()
        if "year" in freq or freq in ("y", "annual", "yearly"):
            return start_dt + relativedelta(years=length - 1)
        if "month" in freq or freq in ("m", "monthly"):
            return start_dt + relativedelta(months=length - 1)
        if "week" in freq or "weekly" in freq:
            return start_dt + timedelta(weeks=length - 1)
        if "day" in freq or "daily" in freq:
            return start_dt + timedelta(days=length - 1)
        if "hour" in freq or "hourly" in freq:
            return start_dt + timedelta(hours=length - 1)
        if "min" in freq or "minute" in freq:
            return start_dt + timedelta(minutes=length - 1)
        if "sec" in freq or "second" in freq:
            return start_dt + timedelta(seconds=length - 1)
        return start_dt + timedelta(days=length - 1)

    def _infer_data_type(self, s: pd.Series) -> str:
        """Infer data type from series values."""
        numeric = pd.to_numeric(s, errors="coerce")
        if s.size > 0:
            num_ratio = numeric.notna().sum() / float(s.size)
            if num_ratio >= 0.9:
                return "numeric"
        dt = pd.to_datetime(s, errors="coerce")
        if s.size > 0:
            dt_ratio = dt.notna().sum() / float(s.size)
            if dt_ratio >= 0.9:
                return "date"
        return "categorical"

    def _compute_gaps(self, s: pd.Series):
        """Return (has_gaps:bool, gap_percentage:float)"""
        n = len(s)
        if n == 0:
            return (False, 0.0)
        gaps = s.isna().sum()
        gap_pct = float(round(100.0 * gaps / n, 3))
        return (gaps > 0, gap_pct)

    # -------------------- Error injection --------------------
    def _inject_structural_error(
        self, yaml_obj: Dict[str, Any], dataset_name: str
    ) -> Tuple[Dict[str, Any], Dict]:

        def missing_required_id_action(y):
            if "TimeSeriesProfile" in y and "id" in y["TimeSeriesProfile"]:
                y["TimeSeriesProfile"].pop("id")
                return True
            return False

        def typo_in_enum_action(y):
            if "ForecastingModel" in y:
                y["ForecastingModel"]["method"] = "ARUMA"
                return True
            return False

        def wrong_type_for_list_action(y):
            if "Scenario" in y:
                y["Scenario"]["variables"] = "single_variable_id"
                return True
            return False

        def missing_required_section_action(y):
            if "ForecastingModel" in y:
                y.pop("ForecastingModel")
                return True
            return False

        error_options = [
            {
                "type": "missing_required_id",
                "action": missing_required_id_action,
                "description": "User forgot to specify required ID field",
            },
            {
                "type": "typo_in_enum",
                "action": typo_in_enum_action,
                "description": "User made typo in enum value or selected unavailable enum item",
            },
            {
                "type": "wrong_type_for_list",
                "action": wrong_type_for_list_action,
                "description": "User provided string instead of list",
            },
            {
                "type": "missing_required_section",
                "action": missing_required_section_action,
                "description": "User missed entire required section",
            },
        ]

        try:
            total_errors = 0
            for selected_error in error_options:
                success = selected_error["action"](yaml_obj)
                if success:
                    total_errors += 1
            return yaml_obj, {
                "type": "structural",
                "subtype": selected_error["type"],
                "description": selected_error["description"],
                "dataset": dataset_name,
                "total_errors_injected": total_errors,
                "successfully_injected": total_errors > 0,
            }
        except Exception as e:
            print(f"Error injecting structural error: {e}")
            return yaml_obj, {
                "type": "structural",
                "subtype": selected_error["type"],
                "description": selected_error["description"],
                "dataset": dataset_name,
                "total_errors_injected": total_errors,
                "successfully_injected": total_errors > 0,
                "error": str(e),
            }

    def _inject_semantic_error(
        self, yaml_obj: Dict[str, Any], dataset_name: str
    ) -> Tuple[Dict[str, Any], Dict]:
        """Inject realistic semantic errors"""

        def invalid_confidence_action(y):
            if "Scenario" in y:
                y["Scenario"]["confidenceLevel"] = 1.2  # > 1.0
                return True
            return False

        error_options = [
            {
                "type": "date_logic_error",
                "action": lambda y: self._make_end_before_start(y),
                "description": "User set end date before start date",
            },
            {
                "type": "impossible_percentage",
                "action": lambda y: self._make_unreasonable_gap_percentage(y),
                "description": "User set gap percentage > 100%",
            },
            {
                "type": "negative_quality_score",
                "action": lambda y: self._make_negative_quality_score(y),
                "description": "Data processing error resulted in negative quality score",
            },
            {
                "type": "invalid_confidence",
                "action": invalid_confidence_action,
                "description": "User set confidence level above 100%",
            },
        ]

        try:
            total_errors = 0
            for selected_error in error_options:
                success = selected_error["action"](yaml_obj)
                if success:
                    total_errors += 1
            return yaml_obj, {
                "type": "semantic",
                "subtype": selected_error["type"],
                "description": selected_error["description"],
                "dataset": dataset_name,
                "total_errors_injected": total_errors,
                "successfully_injected": total_errors > 0,
            }
        except Exception as e:
            print(f"Error injecting semantic error: {e}")
            return yaml_obj, {
                "type": "semantic",
                "subtype": selected_error["type"],
                "description": selected_error["description"],
                "dataset": dataset_name,
                "total_errors_injected": total_errors,
                "successfully_injected": total_errors > 0,
                "error": str(e),
            }

    def _inject_business_logic_error(
        self, yaml_obj: Dict[str, Any], dataset_name: str
    ) -> Tuple[Dict[str, Any], Dict]:
        """Inject business logic errors"""
        error_options = [
            {
                "type": "model_data_mismatch",
                "action": lambda y: self._create_model_data_mismatch(y),
                "description": "User chose univariate model for multivariate data",
            },
            {
                "type": "overlapping_horizons",
                "action": lambda y: self._create_overlapping_horizons(y),
                "description": "User created overlapping time horizons",
            },
            {
                "type": "unrealistic_forecast_horizon",
                "action": lambda y: self._create_unrealistic_horizon(y),
                "description": "User set forecast horizon longer than historical data",
            },
        ]

        try:
            total_errors = 0
            for selected_error in error_options:
                success = selected_error["action"](yaml_obj)
                if success:
                    total_errors += 1
            return yaml_obj, {
                "type": "business_logic",
                "subtype": selected_error["type"],
                "description": selected_error["description"],
                "dataset": dataset_name,
                "total_errors_injected": total_errors,
                "successfully_injected": total_errors > 0,
            }
        except Exception as e:
            print(f"Error injecting business logic error: {e}")
            return yaml_obj, {
                "type": "business_logic",
                "subtype": selected_error["type"],
                "description": selected_error["description"],
                "dataset": dataset_name,
                "total_errors_injected": total_errors,
                "successfully_injected": total_errors > 0,
                "error": str(e),
            }

    def _inject_data_inconsistency_error(
        self, yaml_obj: Dict[str, Any], dataset_name: str
    ) -> Tuple[Dict[str, Any], Dict]:
        """Inject data inconsistency errors"""

        def broken_reference_action(y):
            if "Scenario" in y:
                y["Scenario"][
                    "baseTimeSeries"
                ] = f"ts-{dataset_name}-999"  # Non-existent reference
                return True
            return False

        error_options = [
            {
                "type": "broken_reference",
                "action": broken_reference_action,
                "description": "User referenced non-existent time series",
            },
            {
                "type": "variable_count_mismatch",
                "action": lambda y: self._create_variable_mismatch(y),
                "description": "Scenario variables dont match time series variables",
            },
            {
                "type": "inconsistent_granularity",
                "action": lambda y: self._create_granularity_mismatch(y),
                "description": "Time series granularity conflicts with horizon dates",
            },
        ]

        try:
            total_errors = 0
            for selected_error in error_options:
                success = selected_error["action"](yaml_obj)
                if success:
                    total_errors += 1
            return yaml_obj, {
                "type": "data_inconsistency",
                "subtype": selected_error["type"],
                "description": selected_error["description"],
                "dataset": dataset_name,
                "total_errors_injected": total_errors,
                "successfully_injected": total_errors > 0,
            }
        except Exception as e:
            print(f"Error injecting data inconsistency error: {e}")  # For debugging
            return yaml_obj, {
                "type": "data_inconsistency",
                "subtype": selected_error["type"],
                "description": selected_error["description"],
                "dataset": dataset_name,
                "total_errors_injected": total_errors,
                "successfully_injected": total_errors > 0,
                "error": str(e),
            }

    # Helper methods for error injection
    def _make_end_before_start(self, yaml_obj: Dict[str, Any]) -> bool:
        try:
            if (
                "TimeSeriesProfile" in yaml_obj
                and "variables" in yaml_obj["TimeSeriesProfile"]
            ):
                variables = yaml_obj["TimeSeriesProfile"]["variables"]
                if variables and len(variables) > 0:
                    var = variables[0]
                    if "startDate" in var:
                        start_dt = pd.to_datetime(var["startDate"])
                        var["endDate"] = (
                            start_dt - pd.Timedelta(days=30)
                        ).isoformat() + "Z"
                        return True
            return False
        except Exception as e:
            print(f"Error in _make_end_before_start: {e}")
            return False

    def _make_unreasonable_gap_percentage(self, yaml_obj: Dict[str, Any]) -> bool:
        try:
            if (
                "TimeSeriesProfile" in yaml_obj
                and "variables" in yaml_obj["TimeSeriesProfile"]
            ):
                variables = yaml_obj["TimeSeriesProfile"]["variables"]
                if variables and len(variables) > 0:
                    variables[0]["gapPercentage"] = 150.0
                    return True
            return False
        except Exception as e:
            print(f"Error in _make_unreasonable_gap_percentage: {e}")
            return False

    def _make_negative_quality_score(self, yaml_obj: Dict[str, Any]) -> bool:
        try:
            if (
                "TimeSeriesProfile" in yaml_obj
                and "variables" in yaml_obj["TimeSeriesProfile"]
            ):
                variables = yaml_obj["TimeSeriesProfile"]["variables"]
                if variables and len(variables) > 0:
                    variables[0]["dataQualityScore"] = -0.3
                    return True
            return False
        except Exception as e:
            print(f"Error in _make_negative_quality_score: {e}")
            return False

    def _create_model_data_mismatch(self, yaml_obj: Dict[str, Any]) -> bool:
        try:
            # Force ARIMA (univariate) for multivariate data
            if "ForecastingModel" in yaml_obj:
                forecasting_model = yaml_obj["ForecastingModel"]
                if forecasting_model.get("seriesType") == "MULTIVARIATE":
                    forecasting_model["method"] = "ARIMA"
                    forecasting_model["parameters"] = ["auto_arima=True"]
                    return True
                elif forecasting_model.get("seriesType") == "UNIVARIATE":
                    forecasting_model["method"] = "VECTOR_AUTOREGRESSIVE"
                    forecasting_model["parameters"] = ["maxlags=15"]
                    return True
            return False
        except Exception as e:
            print(f"Error in _create_model_data_mismatch: {e}")
            return False

    def _create_overlapping_horizons(self, yaml_obj: Dict[str, Any]) -> bool:
        try:
            if "Scenario" in yaml_obj and "horizon" in yaml_obj["Scenario"]:
                horizons = yaml_obj["Scenario"]["horizon"]
                if len(horizons) >= 2:
                    # Make validation start before training ends
                    if "endDate" in horizons[0] and "startDate" in horizons[1]:
                        training_end = pd.to_datetime(
                            horizons[0]["endDate"].replace("Z", ""), utc=True
                        )
                        horizons[1]["startDate"] = (
                            training_end - pd.Timedelta(days=365)
                        ).isoformat() + "Z"
                        return True
            return False
        except Exception as e:
            print(f"Error in _create_overlapping_horizons: {e}")
            return False

    def _create_unrealistic_horizon(self, yaml_obj: Dict[str, Any]) -> bool:
        try:
            # Set forecast horizon to be very long compared to data
            if "Scenario" in yaml_obj and "horizon" in yaml_obj["Scenario"]:
                horizons = yaml_obj["Scenario"]["horizon"]
                if len(horizons) >= 2:
                    start_dt = pd.to_datetime(
                        horizons[0]["startDate"].replace("Z", ""), utc=True
                    )
                    end_dt = pd.to_datetime(
                        horizons[-1]["endDate"].replace("Z", ""), utc=True
                    )
                    training_time_period = end_dt - start_dt
                    # Make test horizon extremely long
                    test_horizon = int(training_time_period.days * 1.1)
                    horizons[-1]["endDate"] = (
                        end_dt + pd.Timedelta(days=test_horizon)
                    ).isoformat() + "Z"
                    return True
            return False
        except Exception as e:
            print(f"Error in _create_unrealistic_horizon: {e}")
            return False

    def _create_variable_mismatch(self, yaml_obj: Dict[str, Any]) -> bool:
        try:
            # Add extra variables to scenario that don't exist in time series
            if "Scenario" in yaml_obj:
                scenario = yaml_obj["Scenario"]
                if "variables" in scenario:
                    existing_vars = (
                        scenario["variables"]
                        if isinstance(scenario["variables"], list)
                        else [scenario["variables"]]
                    )
                    scenario["variables"] = existing_vars + [
                        "dummy_variable_1",
                        "dummy_variable_2",
                    ]
                    return True
            return False
        except Exception as e:
            print(f"Error in _create_variable_mismatch: {e}")
            return False

    def _create_granularity_mismatch(self, yaml_obj: Dict[str, Any]) -> bool:
        try:
            # Set daily granularity but use yearly horizon spacing
            if "TimeSeriesProfile" in yaml_obj:
                yaml_obj["TimeSeriesProfile"]["granularity"] = "DAILY"

                if "Scenario" in yaml_obj and "horizon" in yaml_obj["Scenario"]:
                    horizons = yaml_obj["Scenario"]["horizon"]
                    if horizons and len(horizons) > 0:
                        start = pd.to_datetime(
                            horizons[0]["startDate"].replace("Z", ""), utc=True
                        )
                        # Set horizons 1 year apart (inconsistent with daily granularity)
                        for i, horizon in enumerate(horizons):
                            horizon["startDate"] = (
                                start + pd.DateOffset(years=i)
                            ).isoformat() + "Z"
                            horizon["endDate"] = (
                                start
                                + pd.DateOffset(years=i + 1)
                                - pd.Timedelta(days=1)
                            ).isoformat() + "Z"
                return True
            return False
        except Exception as e:
            print(f"Error in _create_granularity_mismatch: {e}")
            return False


if __name__ == "__main__":
    data_handler = TSFHandler()
    mapper = YAMLMapper(data_handler)

    for tsf_file in Path("src/forespect/experiment/case_studies/raw_data").glob(
        "*.tsf"
    ):
        mapper.register_dataset(tsf_file)

    # Generate valid YAMLs
    mapper.generate_yaml_files(
        Path("src/forespect/experiment/case_studies/yaml_files_wo_error")
    )

    mapper.generate_error_yaml_files(
        Path("src/forespect/experiment/case_studies/yaml_files_with_error"),
        error_types=["structural", "semantic", "business_logic", "data_inconsistency"],
    )

    metrics = mapper.get_mapping_metrics()
    print("mapping Metrics (RQ1):")
    for class_name, data in metrics.items():
        print(data)
        print(f"{class_name}: {data['mapping_coverage']}")

    print("\nInjected Errors:")
    for error in mapper.get_injected_errors():
        print(f"  {error['type']}.{error['subtype']}: {error['successfully_injected']}")
