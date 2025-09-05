import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from forespect.data_processing.DataLoader import TSFHandler
from forespect.data_processing.YAMLMapper import YAMLMapper
from forespect.experiment.utils.ResultsVisualizer import ResultsVisualizer
from forespect.forecasting.ForecastingPipeline import ForecastingPipeline
from forespect.traceability.TraceabilityAnalyzer import (
    AdjustmentRecord,
    AdjustmentTraceabilityAnalyzer,
)
from forespect.validation.MetaModelValidator import MetaModelValidator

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


class ResearchExperiment:
    """Main evaluator class for research questions analysis"""

    def __init__(self, yaml_mapper):
        self.yaml_mapper = yaml_mapper
        self.validator = MetaModelValidator()
        self.tracer = AdjustmentTraceabilityAnalyzer()
        self.forecaster = ForecastingPipeline()
        self.adjustment_records: List[AdjustmentRecord] = []

    def evaluate_rq1_mapping_coverage(self) -> Dict[str, Any]:
        """Evaluate how well metamodel attributes can be dynamically mapped"""
        metrics = self.yaml_mapper.get_mapping_metrics()

        # Calculate overall statistics
        total_attrs = sum(m["total_attrs"] for m in metrics.values())
        total_mapped = sum(m["mapped_attrs"] for m in metrics.values())
        overall_ratio = total_mapped / total_attrs if total_attrs > 0 else 0

        # Detailed analysis per class
        class_analysis = {}
        for class_name, data in metrics.items():
            mapping_score = data["mapping_ratio"]
            class_analysis[class_name] = {
                "mapping_count": data["mapped_attrs"],
                "total_count": data["total_attrs"],
                "mapping_ratio": mapping_score,
                "coverage_percentage": f"{mapping_score * 100:.1f}%",
            }

        print(
            {
                "overall_mapping_ratio": round(overall_ratio, 3),
                "overall_coverage": f"{overall_ratio * 100:.1f}%",
                "total_attributes_analyzed": total_attrs,
                "total_mapped": total_mapped,
                "class_breakdown": class_analysis,
            }
        )

    def evaluate_rq2_error_detection(
        self, error_yaml_dir: Path, valid_yaml_dir: Path, injected_errors: List[Dict]
    ) -> Dict[str, any]:
        """Evaluate error detection capabilities with timing comparison integrated with forecasting pipeline"""

        detection_results = {
            "structural": {"total": 0, "detected": 0, "missed": 0, "timing": []},
            "semantic": {"total": 0, "detected": 0, "missed": 0, "timing": []},
            "business_logic": {"total": 0, "detected": 0, "missed": 0, "timing": []},
            "data_inconsistency": {
                "total": 0,
                "detected": 0,
                "missed": 0,
                "timing": [],
            },
        }

        all_detected_errors = []
        false_positives = 0
        timing_comparisons = []
        pipeline_results = []
        undetected_error_files = []
        time_records_approach = []
        time_records_wo_approach = []

        # Test error detection on files with intentional errors
        error_files = list(error_yaml_dir.glob("*_*.yaml"))
        for error_file in error_files:
            file_name = error_file.name

            # Extract expected error type from filename pattern
            # expected_error_types = self._extract_expected_errors_from_filename(file_name)
            expected_error_types = [
                injected_error
                for injected_error in injected_errors
                if injected_error.get("successfully_injected")
            ]

            # Validation-first approach
            detected_errors, validation_total_time = self.validator.validate_yaml(
                error_file
            )
            if len(detected_errors) == 0:
                undetected_error_files.append(error_file)

            # Runtime-only approach
            runtime_result = self.forecaster.run_without_validation(error_file)
            runtime_detection_time = (
                runtime_result.time_to_error_detection
                if runtime_result.error_detected
                else 0
            )

            time_records_approach.append(validation_total_time)
            time_records_wo_approach.append(runtime_detection_time)

            timing_comparison = {
                "file": file_name,
                "validation_time": validation_total_time,
                "runtime_detection_time": runtime_detection_time,
                "speedup": (
                    runtime_detection_time / validation_total_time
                    if validation_total_time > 0
                    else float("inf")
                ),
                "validation_prevented_runtime_execution": len(detected_errors) > 0,
                "pipeline_completion": {
                    "without_approach": runtime_result.pipeline_completed
                },
            }
            timing_comparisons.append(timing_comparison)

            # Track pipeline performance
            pipeline_results.append(
                {
                    "file": file_name,
                    "runtime_approach": runtime_result,
                    "timing": timing_comparison,
                }
            )

            # Evaluate detection accuracy by mapping detected errors to expected types
            detected_error_types = []
            for error in detected_errors:
                error_category = self._categorize_error(error)
                detected_error_types.append(error_category)
                all_detected_errors.append(error)

            # Update detection statistics
            expected_type = next(
                (
                    item["type"]
                    for item in expected_error_types
                    if item.get("file") == error_file.name
                ),
                None,
            )
            total_injected_errors = [
                item["total_errors_injected"]
                for item in expected_error_types
                if item.get("file") == error_file.name
            ][0]
            if expected_type is not None:
                if len(detection_results) > 0:
                    if expected_type in detection_results:
                        detection_results[expected_type][
                            "total"
                        ] += total_injected_errors
                        detection_results[expected_type]["timing"].append(
                            validation_total_time
                        )

                if len(detected_error_types) > 0:
                    if expected_type in detected_error_types:

                        detection_results[expected_type]["detected"] += len(
                            detected_error_types
                        )
                    else:
                        detection_results[expected_type][
                            "missed"
                        ] += total_injected_errors - len(detected_error_types)

        # Test false positives on valid files
        valid_files = list(valid_yaml_dir.glob("*.yaml"))
        for valid_file in valid_files:
            if not any(
                error_indicator in valid_file.name
                for error_indicator in [
                    "_structural",
                    "_semantic",
                    "_business",
                    "_data",
                ]
            ):
                detected_errors_fp, _ = self.validator.validate_yaml(valid_file)
                false_positives += len(
                    [e for e in detected_errors_fp if e.severity == "ERROR"]
                )

        # Calculate other metrics
        total_errors = sum(cat["total"] for cat in detection_results.values())
        total_detected = sum(cat["detected"] for cat in detection_results.values())
        overall_detection_rate = (
            total_detected / total_errors if total_errors > 0 else 0
        )

        # Per-category analysis
        category_analysis = {}
        for error_type, stats in detection_results.items():
            detection_rate = (
                stats["detected"] / stats["total"] if stats["total"] > 0 else 0
            )
            avg_detection_time = np.mean(stats["timing"]) if stats["timing"] else 0
            category_analysis[error_type] = {
                "total_injected": stats["total"],
                "successfully_detected": stats["detected"],
                "missed": stats["missed"],
                "detection_rate": round(detection_rate, 3),
                "detection_percentage": f"{detection_rate * 100:.1f}%",
                "avg_detection_time_seconds": round(avg_detection_time, 4),
            }

        # Advanced timing analysis
        valid_timing_comparisons = [
            t for t in timing_comparisons if t["runtime_detection_time"] > 0
        ]

        if valid_timing_comparisons:
            avg_validation_time = np.mean(
                [t["validation_time"] for t in valid_timing_comparisons]
            )
            avg_runtime_time = np.mean(
                [t["runtime_detection_time"] for t in valid_timing_comparisons]
            )
            avg_speedup = np.mean(
                [
                    t["speedup"]
                    for t in valid_timing_comparisons
                    if t["speedup"] != float("inf")
                ]
            )
            time_saved_per_error = avg_runtime_time - avg_validation_time
        else:
            avg_validation_time = np.mean(
                [t["validation_time"] for t in timing_comparisons]
            )
            avg_runtime_time = 0
            avg_speedup = 0
            time_saved_per_error = 0

        runtime_failures = sum(
            1
            for r in pipeline_results
            if r["runtime_approach"].error_detected
            and not r["runtime_approach"].pipeline_completed
        )

        print(f"Overall Detection Rate with approach: {overall_detection_rate*100}")
        print(
            f"Overall Detection Rate with pipeline: {(len(valid_timing_comparisons)/total_errors)*100}"
        )
        print(f"False Positives: {false_positives}")
        print(f"Average Validation Time with Approach: {avg_validation_time}")
        print(f"Average Validation Time without approach: {avg_runtime_time}")
        print(
            "Average speed up",
            {avg_speedup},
            "time saved per error",
            {time_saved_per_error},
            "runtime_failures",
            {runtime_failures},
        )

        # visualize results
        run_time_with_approach = [
            t["validation_time"] for t in timing_comparisons if t["validation_time"] > 0
        ]
        run_time_wo_approach = [
            t["runtime_detection_time"]
            for t in timing_comparisons
            if t["runtime_detection_time"] > 0
        ]

        # compute mean and std
        mean_with_approach = np.mean(run_time_with_approach)
        std_with_approach = np.std(run_time_with_approach)

        mean_wo_approach = np.mean(run_time_wo_approach)
        std_wo_approach = np.std(run_time_wo_approach)

        # keep only within 3 std
        filtered_wo_approach = [
            t
            for t in run_time_wo_approach
            if (mean_wo_approach - 3 * std_wo_approach)
            <= t
            <= (mean_wo_approach + 3 * std_wo_approach)
        ]
        filtered_with_approach = [
            t
            for t in run_time_with_approach
            if (mean_with_approach - 3 * std_with_approach)
            <= t
            <= (mean_with_approach + 3 * std_with_approach)
        ]

        visualizer = ResultsVisualizer(filtered_wo_approach, filtered_with_approach)
        visualizer.rq2_results_visualizer()

    def evaluate_rq3_traceability(self, valid_yaml_dir: Path):
        self.tracer.evaluate_provenance_traceability(
            valid_yaml_dir, output_dir / "traceability"
        )

    def _extract_expected_errors_from_filename(self, filename: str) -> List[str]:
        """Extract expected error types from filename patterns"""
        error_types = []

        if "_structural_" in filename:
            error_types.append("structural")
        if "_semantic_" in filename:
            error_types.append("semantic")
        if "_business_" in filename:
            error_types.append("business_logic")
        if "_data_" in filename:
            error_types.append("data_inconsistency")

        # If no specific pattern, try to infer from common error indicators
        if not error_types:
            if "missing" in filename or "required" in filename:
                error_types.append("structural")
            elif "date" in filename or "reference" in filename:
                error_types.append("semantic")
            elif "method" in filename or "invalid" in filename:
                error_types.append("structural")

        return error_types or ["unknown"]

    def _categorize_error(self, error: ValidationError) -> str:
        """Categorize detected errors into standard types"""
        category_mapping = {
            "structural": "structural",
            "semantic": "semantic",
            "business_logic": "business_logic",
            "data_inconsistency": "data_inconsistency",
        }
        return category_mapping.get(error.category, error.category)


if __name__ == "__main__":

    # Initialize components
    data_handler = TSFHandler()
    mapper = YAMLMapper(data_handler)
    experiment = ResearchExperiment(mapper)

    # Register datasets
    raw_data_dir = Path("src/forespect/experiment/case_studies/raw_data")
    for tsf_file in raw_data_dir.glob("*.tsf"):
        mapper.register_dataset(tsf_file)

    # Generate YAML files
    valid_dir = Path("src/forespect/experiment/case_studies/yaml_files_wo_error")
    error_dir = Path("src/forespect/experiment/case_studies/yaml_files_with_error")
    output_dir = Path("src/forespect/experiment/case_studies/evaluation_results")

    mapper.generate_yaml_files(valid_dir)
    mapper.generate_error_yaml_files(error_dir)

    # Run evaluation
    experiment.evaluate_rq1_mapping_coverage()
    experiment.evaluate_rq2_error_detection(
        error_yaml_dir=error_dir,
        valid_yaml_dir=valid_dir,
        injected_errors=mapper.get_injected_errors(),
    )
    experiment.evaluate_rq3_traceability(valid_yaml_dir=valid_dir)
