import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore")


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
    elif pd.isna(obj):
        return None
    else:
        return obj


@dataclass
class ValidationError:
    category: str
    error_type: str
    severity: str
    message: str
    location: str


class MetaModelValidator:
    """Validates YAML files against metamodel constraints with error detection logic"""

    def __init__(self):
        self.validation_start_time = None

    def validate_yaml(self, yaml_path: Path) -> Tuple[List[ValidationError], float]:
        """Validate a single YAML file and return detected errors with timing"""
        self.validation_start_time = time.time()

        try:
            with open(yaml_path, "r") as f:
                data = yaml.safe_load(f)
        except Exception as e:
            validation_time = time.time() - self.validation_start_time
            return [
                ValidationError(
                    "structural",
                    "yaml_parse_error",
                    "ERROR",
                    f"Failed to parse YAML: {str(e)}",
                    str(yaml_path),
                )
            ], validation_time

        detected_errors = []

        detected_errors.extend(self._check_structural_constraints(data, str(yaml_path)))
        detected_errors.extend(self._check_semantic_constraints(data, str(yaml_path)))
        detected_errors.extend(
            self._check_business_logic_constraints(data, str(yaml_path))
        )
        detected_errors.extend(
            self._check_data_consistency_constraints(data, str(yaml_path))
        )

        validation_time = time.time() - self.validation_start_time
        return detected_errors, validation_time

    def _check_structural_constraints(
        self, data: Dict, location: str
    ) -> List[ValidationError]:
        """Check structural constraints independently"""
        errors = []

        # Check required fields existence
        required_sections = ["TimeSeriesProfile", "ForecastingModel", "Scenario"]
        for section in required_sections:
            if section not in data:
                errors.append(
                    ValidationError(
                        "structural",
                        "missing_required_section",
                        "ERROR",
                        f"Required section '{section}' is missing",
                        location,
                    )
                )

        # Check required IDs
        for section in required_sections:
            if section in data:
                if not isinstance(data[section], dict):
                    errors.append(
                        ValidationError(
                            "structural",
                            "invalid_section_type",
                            "ERROR",
                            f"Section '{section}' must be a dictionary",
                            location,
                        )
                    )
                elif "id" not in data[section]:
                    errors.append(
                        ValidationError(
                            "structural",
                            "missing_required_id",
                            "ERROR",
                            f"Required 'id' field missing in {section}",
                            location,
                        )
                    )

        # Check enum values for Forecasting model method
        if "ForecastingModel" in data and isinstance(data["ForecastingModel"], dict):
            method = data["ForecastingModel"].get("method")
            valid_methods = [
                "ARIMA",
                "NEURAL_NETWORK",
                "ENSEMBLE",
                "LINEAR_REGRESSION",
                "RANDOM_FOREST",
                "EXPONENTIAL_SMOOTHING",
                "PROPHET",
                "VECTOR_AUTOREGRESSIVE",
            ]
            if method and method not in valid_methods:
                errors.append(
                    ValidationError(
                        "structural",
                        "invalid_enum_value",
                        "ERROR",
                        f"Invalid method '{method}'. Valid options: {valid_methods}",
                        location,
                    )
                )

        # Check type constraints
        if "Scenario" in data and isinstance(data["Scenario"], dict):
            variables = data["Scenario"].get("variables")
            if variables is not None and not isinstance(variables, list):
                errors.append(
                    ValidationError(
                        "structural",
                        "wrong_type_for_list",
                        "ERROR",
                        f"Field 'variables' must be a list, got {type(variables).__name__}: '{variables}'",
                        location,
                    )
                )

        return errors

    def _check_semantic_constraints(
        self, data: Dict, location: str
    ) -> List[ValidationError]:
        """Check semantic constraints independently"""
        errors = []

        # Check date logic
        if "TimeSeriesProfile" in data and isinstance(data["TimeSeriesProfile"], dict):
            variables = data["TimeSeriesProfile"].get("variables", [])
            if isinstance(variables, list):
                for i, var in enumerate(variables):
                    if (
                        isinstance(var, dict)
                        and "startDate" in var
                        and "endDate" in var
                    ):
                        try:
                            # Handle both formats: with and without Z suffix
                            start_str = (
                                var["startDate"].replace("Z", "")
                                if var["startDate"].endswith("Z")
                                else var["startDate"]
                            )
                            end_str = (
                                var["endDate"].replace("Z", "")
                                if var["endDate"].endswith("Z")
                                else var["endDate"]
                            )

                            start_dt = pd.to_datetime(start_str, utc=True)
                            end_dt = pd.to_datetime(end_str, utc=True)

                            if end_dt < start_dt:
                                errors.append(
                                    ValidationError(
                                        "semantic",
                                        "date_logic_error",
                                        "ERROR",
                                        f"Variable {i}: end date {var['endDate']} is before start date {var['startDate']}",
                                        location,
                                    )
                                )
                        except Exception as e:
                            errors.append(
                                ValidationError(
                                    "semantic",
                                    "invalid_date_format",
                                    "ERROR",
                                    f"Variable {i}: Invalid date format - {str(e)}",
                                    location,
                                )
                            )

                    # Check gap percentage
                    if isinstance(var, dict):
                        gap_pct = var.get("gapPercentage")
                        if gap_pct is not None and (gap_pct > 100 or gap_pct < 0):
                            errors.append(
                                ValidationError(
                                    "semantic",
                                    "impossible_percentage",
                                    "ERROR",
                                    f"Variable {i}: gap percentage {gap_pct}% must be between 0 and 100",
                                    location,
                                )
                            )

                        # Check quality score
                        quality = var.get("dataQualityScore")
                        if quality is not None and (quality < 0 or quality > 1):
                            errors.append(
                                ValidationError(
                                    "semantic",
                                    (
                                        "negative_quality_score"
                                        if quality < 0
                                        else "invalid_quality_score"
                                    ),
                                    "ERROR",
                                    f"Variable {i}: quality score {quality} must be between 0 and 1",
                                    location,
                                )
                            )

        # Check confidence level
        if "Scenario" in data and isinstance(data["Scenario"], dict):
            confidence = data["Scenario"].get("confidenceLevel")
            if confidence is not None and (confidence <= 0 or confidence > 1):
                errors.append(
                    ValidationError(
                        "semantic",
                        "invalid_confidence",
                        "ERROR",
                        f"Confidence level {confidence} must be between 0 and 1 (exclusive of 0)",
                        location,
                    )
                )

        return errors

    def _check_business_logic_constraints(
        self, data: Dict, location: str
    ) -> List[ValidationError]:
        """Check business logic constraints independently"""
        errors = []

        # Check model-data alignment
        if "ForecastingModel" in data and isinstance(data["ForecastingModel"], dict):
            method = data["ForecastingModel"].get("method")
            series_type = data["ForecastingModel"].get("seriesType", "").lower()

            # Detect UNIVARIATE model with MULTIVARIATE data
            if method == "ARIMA" and series_type == "MULTIVARIATE":
                errors.append(
                    ValidationError(
                        "business_logic",
                        "model_data_mismatch",
                        "ERROR",
                        "ARIMA is a UNIVARIATE method but series type is MULTIVARIATE",
                        location,
                    )
                )

            # Detect MULTIVARIATE model with UNIVARIATE data
            elif method == "VECTOR_AUTOREGRESSIVE" and series_type == "UNIVARIATE":
                errors.append(
                    ValidationError(
                        "business_logic",
                        "model_data_mismatch",
                        "ERROR",
                        "VECTOR_AUTOREGRESSIVE is a MULTIVARIATE method but series type is UNIVARIATE",
                        location,
                    )
                )

        # Check horizon overlaps
        if "Scenario" in data and isinstance(data["Scenario"], dict):
            horizons = data["Scenario"].get("horizon", [])
            if isinstance(horizons, list) and len(horizons) > 1:
                for i in range(len(horizons) - 1):
                    try:
                        if isinstance(horizons[i], dict) and isinstance(
                            horizons[i + 1], dict
                        ):
                            current_end_str = (
                                horizons[i].get("endDate", "").replace("Z", "")
                            )
                            next_start_str = (
                                horizons[i + 1].get("startDate", "").replace("Z", "")
                            )

                            current_end = pd.to_datetime(current_end_str, utc=True)
                            next_start = pd.to_datetime(next_start_str, utc=True)

                            if next_start < current_end:
                                errors.append(
                                    ValidationError(
                                        "business_logic",
                                        "overlapping_horizons",
                                        "ERROR",
                                        f"Horizon {i} ends ({horizons[i]['endDate']}) after horizon {i+1} starts ({horizons[i+1]['startDate']})",
                                        location,
                                    )
                                )
                    except Exception as e:
                        errors.append(
                            ValidationError(
                                "business_logic",
                                "invalid_horizon_dates",
                                "ERROR",
                                f"Invalid date format in horizon {i} or {i+1}: {str(e)}",
                                location,
                            )
                        )

        if (
            "TimeSeriesProfile" in data
            and isinstance(data["TimeSeriesProfile"], dict)
            and "Scenario" in data
            and isinstance(data["Scenario"], dict)
        ):
            granularity = data["TimeSeriesProfile"].get("granularity", "").upper()
            horizons = data["Scenario"].get("horizon", [])

            if (
                granularity == "DAILY"
                and isinstance(horizons, list)
                and len(horizons) >= 1
            ):
                try:
                    for horizon in horizons:
                        if not isinstance(horizon, dict):
                            continue

                        start_str = horizon.get("startDate", "").replace("Z", "")
                        end_str = horizon.get("endDate", "").replace("Z", "")

                        if not start_str or not end_str:
                            continue

                        start = pd.to_datetime(start_str, utc=True)
                        end = pd.to_datetime(end_str, utc=True)

                        span = (end - start).days

                        # If a daily horizon spans longer than ~90 days, flag it
                        # (tolerance allows seasonal horizons, but blocks yearly)
                        if span > 90:
                            errors.append(
                                ValidationError(
                                    "business_logic",
                                    "inconsistent_granularity",
                                    "WARNING",
                                    f"Daily granularity inconsistent with horizon span of {span} days",
                                    location,
                                )
                            )
                            break

                    # Check consecutive horizon gaps
                    for i in range(len(horizons) - 1):
                        h1 = horizons[i]
                        h2 = horizons[i + 1]
                        if not isinstance(h1, dict) or not isinstance(h2, dict):
                            continue

                        h1_end = pd.to_datetime(
                            h1.get("endDate", "").replace("Z", ""), utc=True
                        )
                        h2_start = pd.to_datetime(
                            h2.get("startDate", "").replace("Z", ""), utc=True
                        )

                        gap = (h2_start - h1_end).days
                        if (
                            gap > 30
                        ):  # daily granularity should nOt skip more than ~1 month
                            errors.append(
                                ValidationError(
                                    "business_logic",
                                    "inconsistent_granularity",
                                    "WARNING",
                                    f"Daily granularity inconsistent with horizon gap of {gap} days",
                                    location,
                                )
                            )
                            break

                except Exception as e:
                    print(f"Granularity mismatch detection error: {e}")

        return errors

    def _check_data_consistency_constraints(
        self, data: Dict, location: str
    ) -> List[ValidationError]:
        """Check data consistency constraints independently"""
        errors = []

        if "Scenario" in data and isinstance(data["Scenario"], dict):
            base_ts = data["Scenario"].get("baseTimeSeries")
            model_ref = data["Scenario"].get("forecastingModel")

            ts_id = None
            if "TimeSeriesProfile" in data and isinstance(
                data["TimeSeriesProfile"], dict
            ):
                ts_id = data["TimeSeriesProfile"].get("id")

            model_id = None
            if "ForecastingModel" in data and isinstance(
                data["ForecastingModel"], dict
            ):
                model_id = data["ForecastingModel"].get("id")

            # Detect broken references
            if base_ts and ts_id and base_ts != ts_id:
                # Check for non-existent reference
                if base_ts.endswith("-999") or "fake" in base_ts.lower():
                    errors.append(
                        ValidationError(
                            "data_inconsistency",
                            "broken_reference",
                            "ERROR",
                            f"Scenario references non-existent time series '{base_ts}'",
                            location,
                        )
                    )
                else:
                    errors.append(
                        ValidationError(
                            "data_inconsistency",
                            "broken_reference",
                            "ERROR",
                            f"Scenario references time series '{base_ts}' but available ID is '{ts_id}'",
                            location,
                        )
                    )

            if model_ref and model_id and model_ref != model_id:
                errors.append(
                    ValidationError(
                        "data_inconsistency",
                        "broken_model_reference",
                        "ERROR",
                        f"Scenario references model '{model_ref}' but available ID is '{model_id}'",
                        location,
                    )
                )

            # Check variable consistency - detect dummy or variables
            scenario_vars = data["Scenario"].get("variables", [])
            if isinstance(scenario_vars, list):
                scenario_vars_set = set(scenario_vars)

                ts_vars_set = set()
                if "TimeSeriesProfile" in data and isinstance(
                    data["TimeSeriesProfile"], dict
                ):
                    variables = data["TimeSeriesProfile"].get("variables", [])
                    if isinstance(variables, list):
                        ts_vars_set = set(
                            var.get("id", "")
                            for var in variables
                            if isinstance(var, dict)
                        )

                missing_vars = scenario_vars_set - ts_vars_set
                fake_vars = [
                    var for var in missing_vars if "fake" in var.lower() or var == ""
                ]

                if missing_vars:
                    if fake_vars:
                        errors.append(
                            ValidationError(
                                "data_inconsistency",
                                "variable_count_mismatch",
                                "ERROR",
                                f"Scenario references fake/invalid variables: {sorted(list(missing_vars))}",
                                location,
                            )
                        )
                    else:
                        errors.append(
                            ValidationError(
                                "data_inconsistency",
                                "variable_count_mismatch",
                                "ERROR",
                                f"Scenario references variables not found in time series: {sorted(list(missing_vars))}",
                                location,
                            )
                        )

        return errors
