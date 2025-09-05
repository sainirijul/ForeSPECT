import uuid
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from forespect.data_processing.DataLoader import TSFHandler
from forespect.forecasting.ForecastingPipeline import SimpleForecaster

warnings.filterwarnings("ignore")


@dataclass
class TraceabilityNode:
    """Represents a node in the traceability chain"""

    trace_id: str
    parent_trace_id: Optional[str] = None
    children_trace_ids: List[str] = field(default_factory=list)
    depth_level: int = 0
    creation_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class AdjustmentRecord:
    """Enhanced adjustment record with proper traceability"""

    adjustment_id: str
    variable_id: str
    forecast_index: int
    adjustment_type: str  # MULTIPLICATIVE, ADDITIVE, REPLACEMENT
    original_value: float
    adjusted_value: float
    adjustment_factor: float
    timestamp: str
    rationale: str
    applied_by: str
    trace_id: str
    parent_trace_id: Optional[str] = None
    traceability_node: Optional[TraceabilityNode] = None

    def __post_init__(self):
        if self.traceability_node is None:
            self.traceability_node = TraceabilityNode(
                trace_id=self.trace_id, parent_trace_id=self.parent_trace_id
            )

    def is_reversible(self) -> bool:
        """Check if adjustment can be reversed"""
        return self.adjustment_type in {"MULTIPLICATIVE", "ADDITIVE"}

    def is_auditable(self) -> bool:
        """All adjustments are auditable"""
        return True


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


class TraceabilityGraph:
    """Manages the traceability graph structure"""

    def __init__(self):
        self.nodes: Dict[str, TraceabilityNode] = {}
        self.adjustment_records: Dict[str, AdjustmentRecord] = {}

    def add_record(self, record: AdjustmentRecord):
        """Add an adjustment record to the graph"""
        self.adjustment_records[record.trace_id] = record
        self.nodes[record.trace_id] = record.traceability_node

        # Update parent-child relationships
        if record.parent_trace_id and record.parent_trace_id in self.nodes:
            parent_node = self.nodes[record.parent_trace_id]
            parent_node.children_trace_ids.append(record.trace_id)
            record.traceability_node.depth_level = parent_node.depth_level + 1

    def get_forward_chain(self, trace_id: str) -> List[AdjustmentRecord]:
        """Get forward traceability chain (root to current)"""
        chain = []
        current_id = trace_id

        # Build path to root
        path_to_root = []
        while current_id:
            if current_id in self.adjustment_records:
                path_to_root.append(current_id)
                current_id = self.adjustment_records[current_id].parent_trace_id
            else:
                break

        # Reverse to get root-to-current order
        for trace_id in reversed(path_to_root):
            chain.append(self.adjustment_records[trace_id])

        return chain

    def get_backward_chain(self, trace_id: str) -> List[AdjustmentRecord]:
        """Get backward traceability chain (current to root)"""
        chain = []
        current_id = trace_id

        while current_id and current_id in self.adjustment_records:
            record = self.adjustment_records[current_id]
            chain.append(record)
            current_id = record.parent_trace_id

        return chain

    def get_lineage_depth(self, trace_id: str) -> int:
        """Get the lineage depth for a trace"""
        # if trace_id in self.nodes:
        #     return self.nodes[trace_id].depth_level
        # return 0

        seen = set()
        depth = 0
        current = trace_id
        while current:
            if current in seen:
                raise ValueError("Cycle detected")
            seen.add(current)
            parent = self.adjustment_records.get(current)
            if not parent or parent.parent_trace_id is None:
                return depth
            depth += 1
            current = parent.parent_trace_id
        return depth


class AdjustmentTraceabilityAnalyzer:
    """Main class for adjustment traceability analysis"""

    def __init__(self):
        # Reset graph for each analysis to avoid accumulation
        self.reset_analysis_state()

    def reset_analysis_state(self):
        """Reset the analysis state for a fresh run"""
        self.traceability_graph = TraceabilityGraph()

    def evaluate_provenance_traceability(
        self, yaml_files_dir: Path, output_dir: Path
    ) -> Dict[str, Any]:
        """Evaluate traceability capabilities through forecasting and adjustments"""
        output_dir.mkdir(parents=True, exist_ok=True)

        # Reset state for fresh analysis
        self.reset_analysis_state()

        traceability_results = {
            "scenarios_processed": 0,
            "forecasts_generated": 0,
            "adjustments_made": 0,
            "adjustment_types": {},
            "traceability_records": [],
            "forward_success": 0,
            "backward_success": 0,
            "total_trace_attempts": 0,
        }

        # Process each valid YAML file
        for yaml_file in yaml_files_dir.glob("*.yaml"):
            try:
                # Create a fresh traceability graph for each scenario
                scenario_graph = TraceabilityGraph()

                scenario_results = self._process_scenario_for_traceability(
                    yaml_file, output_dir, scenario_graph
                )

                # Debug logging
                print(f"Scenario {yaml_file.name}:")
                print(f"  - Adjustments made: {scenario_results['adjustments_made']}")
                print(f"  - Trace records: {len(scenario_results['trace_records'])}")
                print(f"  - Forward success: {scenario_results['forward_success']}")
                print(f"  - Backward success: {scenario_results['backward_success']}")
                print(f"  - Total attempts: {scenario_results['total_attempts']}")

                # Aggregate results
                traceability_results["scenarios_processed"] += 1
                traceability_results["forecasts_generated"] += scenario_results[
                    "forecasts_generated"
                ]
                traceability_results["adjustments_made"] += scenario_results[
                    "adjustments_made"
                ]
                traceability_results["forward_success"] += scenario_results[
                    "forward_success"
                ]
                traceability_results["backward_success"] += scenario_results[
                    "backward_success"
                ]
                traceability_results["total_trace_attempts"] += scenario_results[
                    "total_attempts"
                ]

                # Track adjustment types
                for adj_type, count in scenario_results["adjustment_types"].items():
                    traceability_results["adjustment_types"][adj_type] = (
                        traceability_results["adjustment_types"].get(adj_type, 0)
                        + count
                    )

                traceability_results["traceability_records"].extend(
                    scenario_results["trace_records"]
                )

                # Merge scenario graph into main graph for overall statistics
                for _, record in scenario_graph.adjustment_records.items():
                    self.traceability_graph.add_record(record)

            except Exception as e:
                print(f"Error processing {yaml_file}: {str(e)}")
                continue

        # Calculate final metrics
        total_attempts = traceability_results["total_trace_attempts"]
        forward_rate = (
            traceability_results["forward_success"] / total_attempts
            if total_attempts > 0
            else 0
        )
        backward_rate = (
            traceability_results["backward_success"] / total_attempts
            if total_attempts > 0
            else 0
        )

        # Calculate average lineage depth
        avg_depth = (
            np.mean(
                [
                    record["lineage_depth"]
                    for record in traceability_results["traceability_records"]
                ]
            )
            if traceability_results["traceability_records"]
            else 0
        )

        print("\nOverall Results:")
        print(
            f"  - Total graph records: {len(self.traceability_graph.adjustment_records)}"
        )
        print(
            f"  - Total scenario records: {len(traceability_results['traceability_records'])}"
        )
        print(f"  - Forward rate: {forward_rate:.3f}")
        print(f"  - Backward rate: {backward_rate:.3f}")
        print(f"  - Adjustment types: {traceability_results['adjustment_types']}")
        print(f"  - AverageDepth: {avg_depth}")

    def _process_scenario_for_traceability(
        self, yaml_file: Path, output_dir: Path, scenario_graph: TraceabilityGraph
    ) -> Dict[str, Any]:
        """Process a single scenario file for traceability analysis"""
        with open(yaml_file, "r") as f:
            scenario_data = yaml.safe_load(f)

        raw_data_path = Path(
            str(yaml_file)
            .replace("yaml_files_wo_error", "raw_data")
            .replace(".yaml", ".tsf")
        )
        data_handler = TSFHandler()
        info = data_handler.convert_tsf_to_dataframe(raw_data_path)
        scenario_results = {
            "forecasts_generated": 0,
            "adjustments_made": 0,
            "adjustment_types": {},
            "trace_records": [],
            "forward_success": 0,
            "backward_success": 0,
            "total_attempts": 0,
        }

        variables = scenario_data.get("TimeSeriesProfile", {}).get("variables", [])
        model_method = scenario_data.get("ForecastingModel", {}).get(
            "method", "LINEAR_REGRESSION"
        )

        if not variables:
            return scenario_results

        # Process a subset of variables
        num_variables_to_process = min(3, len(variables))
        selected_variables = np.random.choice(
            len(variables), size=num_variables_to_process, replace=False
        )

        for var_idx in selected_variables:
            variable = variables[var_idx]

            # Fetch historical data
            historical_data = info["data"]["series_value"][
                info["data"]["series_name"] == variable.get("name")
            ].values

            # Generate forecast
            forecaster = SimpleForecaster(method=model_method)
            forecasts, confidence_bounds = forecaster.fit_predict(
                historical_data[0], forecast_steps=10, normalize_data=False
            )
            scenario_results["forecasts_generated"] += 1

            # Apply adjustments with traceability
            num_adjustments = np.random.randint(2, 5)  # 2-4 adjustments per variable
            _, adjustment_records = self._apply_adjustments_with_traceability(
                variable, forecasts, confidence_bounds, num_adjustments, scenario_graph
            )

            scenario_results["adjustments_made"] += len(adjustment_records)

            # Track adjustment types
            for record in adjustment_records:
                adj_type = record.adjustment_type
                scenario_results["adjustment_types"][adj_type] = (
                    scenario_results["adjustment_types"].get(adj_type, 0) + 1
                )

            # Test traceability for each adjustment
            for record in adjustment_records:
                forward_success = self._test_forward_traceability(
                    forecasts, record, scenario_graph
                )
                backward_success = self._test_backward_traceability(
                    record, scenario_graph
                )

                if forward_success:
                    scenario_results["forward_success"] += 1
                if backward_success:
                    scenario_results["backward_success"] += 1

                scenario_results["total_attempts"] += 1

                scenario_results["trace_records"].append(
                    {
                        "adjustment_id": record.adjustment_id,
                        "variable_id": record.variable_id,
                        "trace_id": record.trace_id,
                        "lineage_depth": scenario_graph.get_lineage_depth(
                            record.trace_id
                        ),
                        "forward_traceable": forward_success,
                        "backward_traceable": backward_success,
                        "adjustment_type": record.adjustment_type,
                    }
                )

        # Save scenario with adjustments
        if scenario_results["adjustments_made"] > 0:
            updated_scenario = self._update_scenario_with_adjustments(
                scenario_data, scenario_graph
            )
            updated_scenario = convert_numpy_types(updated_scenario)
            output_file = output_dir / f"{yaml_file.stem}_with_adjustments.yaml"
            with open(output_file, "w") as f:
                yaml.safe_dump(updated_scenario, f, sort_keys=False)

        return scenario_results

    def _apply_adjustments_with_traceability(
        self,
        variable: Dict,
        forecasts: np.ndarray,
        confidence_bounds: np.ndarray,
        num_adjustments: int,
        scenario_graph: TraceabilityGraph,
    ) -> Tuple[np.ndarray, List[AdjustmentRecord]]:
        """Apply adjustments to forecasts with proper traceability tracking"""
        adjusted_forecasts = forecasts.copy()
        adjustment_records = []
        parent_trace_id = None

        adjustment_weights = [0.34, 0.33, 0.33]
        adjustment_types = ["MULTIPLICATIVE", "ADDITIVE", "REPLACEMENT"]

        for i in range(num_adjustments):
            # Select random forecast index
            forecast_idx = np.random.randint(0, len(adjusted_forecasts))

            # Store the CURRENT value at this index (which may be already adjusted)
            current_value = adjusted_forecasts[forecast_idx]

            adj_type = np.random.choice(adjustment_types, p=adjustment_weights)
            trace_id = str(uuid.uuid4())

            if adj_type == "MULTIPLICATIVE":
                factor = np.random.uniform(0.9, 1.1)
                adjusted_value = current_value * factor
                adjustment_factor = factor
            elif adj_type == "ADDITIVE":
                factor = np.random.uniform(
                    -abs(current_value) * 0.1, abs(current_value) * 0.1
                )
                adjusted_value = current_value + factor
                adjustment_factor = factor
            else:  # REPLACEMENT
                adjusted_value = np.random.uniform(
                    current_value * 0.95, current_value * 1.05
                )
                adjustment_factor = adjusted_value

            # Apply adjustment
            adjusted_forecasts[forecast_idx] = adjusted_value

            # Create adjustment record - originalValue is what was there before this adjustment
            record = AdjustmentRecord(
                adjustment_id=f"adj-{uuid.uuid4().hex[:8]}",
                variable_id=variable.get("id", f"var_{hash(str(variable)) % 1000}"),
                forecast_index=forecast_idx,
                adjustment_type=str(adj_type),
                original_value=float(current_value),  # Value before this adjustment
                adjusted_value=float(adjusted_value),  # Value after this adjustment
                adjustment_factor=float(adjustment_factor),
                timestamp=datetime.now().isoformat(),
                rationale=f"Business rule adjustment: {adj_type.lower()}",
                applied_by="forecast_analyst",
                trace_id=trace_id,
                parent_trace_id=parent_trace_id,
            )

            # Add to scenario-specific traceability graph
            scenario_graph.add_record(record)
            adjustment_records.append(record)

            # Set parent for next adjustment (chain them together)
            parent_trace_id = trace_id

        return adjusted_forecasts, adjustment_records

    def _test_forward_traceability(
        self,
        original_forecasts: np.ndarray,
        target_record: AdjustmentRecord,
        scenario_graph: TraceabilityGraph,
    ) -> bool:
        """Test if we can trace forward from original to adjusted value"""
        try:
            # Get the forward chain
            forward_chain = scenario_graph.get_forward_chain(target_record.trace_id)

            if not forward_chain:
                return False

            print(f"  Testing forward trace for {target_record.trace_id}")
            print(f"    Target adjustment affects index {target_record.forecast_index}")

            # Check if this is a single adjustment or a chain affecting the same index
            target_index = target_record.forecast_index
            chain_affects_same_index = all(
                record.forecast_index == target_index for record in forward_chain
            )

            if not chain_affects_same_index:
                print(
                    f"    Chain affects multiple indices: {[r.forecast_index for r in forward_chain]}"
                )
                # For multi-index chains, we can only verify individual adjustments
                return self._verify_individual_adjustment(
                    original_forecasts, target_record
                )

            # Apply all adjustments in sequence to a copy of original forecasts
            test_forecasts = original_forecasts.copy()

            print(
                f"    Chain length: {len(forward_chain)} (all affect index {target_index})"
            )
            print(
                f"    Original forecast[{target_index}]: {original_forecasts[target_index]:.4f}"
            )

            for i, record in enumerate(forward_chain):
                idx = record.forecast_index
                if not (0 <= idx < len(test_forecasts)):
                    print(f"    Invalid index {idx} for record {record.adjustment_id}")
                    return False

                old_val = test_forecasts[idx]

                if record.adjustment_type == "MULTIPLICATIVE":
                    test_forecasts[idx] *= record.adjustment_factor
                elif record.adjustment_type == "ADDITIVE":
                    test_forecasts[idx] += record.adjustment_factor
                else:  # REPLACEMENT
                    test_forecasts[idx] = record.adjustment_factor

                print(
                    f"    Step {i+1}: {record.adjustment_type} {old_val:.4f} -> {test_forecasts[idx]:.4f} (factor: {record.adjustment_factor:.4f})"
                )

            # Check if final value matches target
            final_value = test_forecasts[target_record.forecast_index]
            expected_value = target_record.adjusted_value
            matches = np.isclose(final_value, expected_value, rtol=1e-5, atol=1e-8)

            print(
                f"    Final: {final_value:.4f}, Expected: {expected_value:.4f}, Match: {matches}"
            )
            return matches

        except Exception as e:
            print(f"    Forward trace failed: {str(e)}")
            return False

    def _verify_individual_adjustment(
        self, original_forecasts: np.ndarray, record: AdjustmentRecord
    ) -> bool:
        """Verify a single adjustment in isolation"""
        try:
            idx = record.forecast_index
            if not (0 <= idx < len(original_forecasts)):
                return False

            # For individual verification, we need to check if this adjustment
            # was applied correctly given its recorded original_value
            expected_result = None

            if record.adjustment_type == "MULTIPLICATIVE":
                expected_result = record.original_value * record.adjustment_factor
            elif record.adjustment_type == "ADDITIVE":
                expected_result = record.original_value + record.adjustment_factor
            else:  # REPLACEMENT
                expected_result = record.adjustment_factor

            matches = np.isclose(
                expected_result, record.adjusted_value, rtol=1e-5, atol=1e-8
            )
            print(
                f"    Individual verification: {record.original_value:.4f} -> {expected_result:.4f} vs recorded {record.adjusted_value:.4f}, Match: {matches}"
            )
            return matches

        except Exception as e:
            print(f"    Individual verification failed: {str(e)}")
            return False

    def _test_backward_traceability(
        self, record: AdjustmentRecord, scenario_graph: TraceabilityGraph
    ) -> bool:
        """Test if we can trace backward by reconstructing the original forecast state"""
        try:
            # Get backward chain (latest to earliest)
            backward_chain = scenario_graph.get_backward_chain(record.trace_id)

            if not backward_chain:
                print(f"  No backward chain for {record.trace_id}")
                return False

            print(f"  Testing backward trace for {record.trace_id}")
            print(f"    Target adjustment affects index {record.forecast_index}")

            # Check if the chain affects the same forecast index
            target_index = record.forecast_index
            chain_affects_same_index = all(
                r.forecast_index == target_index for r in backward_chain
            )

            if not chain_affects_same_index:
                print(
                    f"    Chain affects multiple indices: {[r.forecast_index for r in backward_chain]}"
                )
                # For multi-index chains, we can only verify individual adjustments
                return self._verify_individual_adjustment_backward(record)

            # Check if any adjustment is REPLACEMENT (irreversible)
            replacement_adjustments = [
                r for r in backward_chain if r.adjustment_type == "REPLACEMENT"
            ]
            if replacement_adjustments:
                print(
                    f"  Cannot reverse chain containing REPLACEMENT adjustments: {[r.adjustment_id for r in replacement_adjustments]}"
                )
                return False

            print(
                f"    Chain length: {len(backward_chain)} (all affect index {target_index})"
            )

            # Get the root (earliest) adjustment's original value
            root_record = backward_chain[-1]
            expected_original = root_record.original_value

            print(f"    Expected original value: {expected_original:.4f}")
            print(f"    Final adjusted value: {record.adjusted_value:.4f}")

            # Step-by-step reversal (method 1)
            current_value = record.adjusted_value

            # Reverse each adjustment in reverse order (latest first)
            for i, adj_record in enumerate(backward_chain):
                old_val = current_value

                if adj_record.adjustment_type == "MULTIPLICATIVE":
                    if abs(adj_record.adjustment_factor) < 1e-10:
                        print("    Cannot reverse: adjustment factor too close to zero")
                        return False
                    current_value = current_value / adj_record.adjustment_factor
                elif adj_record.adjustment_type == "ADDITIVE":
                    current_value = current_value - adj_record.adjustment_factor

                print(
                    f"Step {i+1}: Reverse {adj_record.adjustment_type} {old_val:.4f} -> {current_value:.4f} (factor: {adj_record.adjustment_factor:.4f})"
                )

            # Forward verification - start from original and apply all adjustments (method 2)
            forward_chain = scenario_graph.get_forward_chain(record.trace_id)
            verification_value = expected_original

            print(f"    Forward verification: starting from {verification_value:.4f}")
            for i, adj_record in enumerate(forward_chain):
                if adj_record.adjustment_type == "MULTIPLICATIVE":
                    verification_value *= adj_record.adjustment_factor
                elif adj_record.adjustment_type == "ADDITIVE":
                    verification_value += adj_record.adjustment_factor
                print(
                    f"    Verify step {i+1}: {adj_record.adjustment_type} -> {verification_value:.4f}"
                )

            # Both methods should give consistent results
            backward_match = np.isclose(
                current_value, expected_original, rtol=1e-5, atol=1e-8
            )
            forward_match = np.isclose(
                verification_value, record.adjusted_value, rtol=1e-5, atol=1e-8
            )

            print(
                f"    Backward result: {current_value:.4f}, Expected: {expected_original:.4f}, Match: {backward_match}"
            )
            print(
                f"    Forward verification: {verification_value:.4f}, Expected: {record.adjusted_value:.4f}, Match: {forward_match}"
            )

            return backward_match and forward_match

        except Exception as e:
            print(f"    Backward trace failed: {str(e)}")
            return False

    def _verify_individual_adjustment_backward(self, record: AdjustmentRecord) -> bool:
        """Verify backward traceability for individual adjustments that don't form a chain"""
        try:
            # For individual adjustments, we can only verify the mathematical consistency
            # of the adjustment itself, not a chain

            if record.adjustment_type == "REPLACEMENT":
                print("    Individual REPLACEMENT adjustment - not reversible")
                return False

            # Verify that applying the adjustment to original_value gives adjusted_value
            expected_result = None

            if record.adjustment_type == "MULTIPLICATIVE":
                expected_result = record.original_value * record.adjustment_factor
                # Verify reverse: adjusted_value / factor should equal original_value
                reverse_result = record.adjusted_value / record.adjustment_factor
            elif record.adjustment_type == "ADDITIVE":
                expected_result = record.original_value + record.adjustment_factor
                # Verify reverse: adjusted_value - factor should equal original_value
                reverse_result = record.adjusted_value - record.adjustment_factor
            else:
                return False

            forward_match = np.isclose(
                expected_result, record.adjusted_value, rtol=1e-5, atol=1e-8
            )
            backward_match = np.isclose(
                reverse_result, record.original_value, rtol=1e-5, atol=1e-8
            )

            print("    Individual backward check:")
            print(
                f"      Forward: {record.original_value:.4f} -> {expected_result:.4f} vs {record.adjusted_value:.4f}, Match: {forward_match}"
            )
            print(
                f"      Backward: {record.adjusted_value:.4f} -> {reverse_result:.4f} vs {record.original_value:.4f}, Match: {backward_match}"
            )

            return forward_match and backward_match

        except Exception as e:
            print(f"    Individual backward verification failed: {str(e)}")
            return False

    def _update_scenario_with_adjustments(
        self, scenario_data: Dict, traceability_graph: TraceabilityGraph
    ) -> Dict:
        """Update scenario with adjustment metadata following metamodel schema"""
        updated_scenario = scenario_data.copy()

        # Convert adjustment records to scenario format
        adjustments = []
        for trace_id, record in traceability_graph.adjustment_records.items():
            adjustment = {
                "id": record.adjustment_id,
                "name": f"{record.adjustment_type.title()} Adjustment",
                "adjustmentType": str(record.adjustment_type),
                "forecastIndex": record.forecast_index,
                "value": record.adjusted_value,
                "percentage": (
                    ((record.adjusted_value / record.original_value) - 1) * 100
                    if record.original_value != 0
                    else 0
                ),
                "formula": self._generate_adjustment_formula(record),
                "rationale": record.rationale,
                "appliedBy": record.applied_by,
                "appliedAt": record.timestamp,
                "isReversible": record.is_reversible(),
                "isAuditable": record.is_auditable(),
                "traceId": record.trace_id,
                "parentTraceId": record.parent_trace_id,
                "lineageDepth": traceability_graph.get_lineage_depth(record.trace_id),
                "timeRange": {
                    "startDate": record.timestamp,
                    "endDate": record.timestamp,
                    "pattern": "single_point",
                },
                "adjustmentImpact": {
                    "impactMagnitude": abs(
                        record.adjusted_value - record.original_value
                    ),
                    "impactDirection": (
                        "POSITIVE"
                        if record.adjusted_value > record.original_value
                        else "NEGATIVE"
                    ),
                    "affectedPeriods": 1,
                    "affectedDataPoints": [
                        {
                            "id": f"dp_{record.variable_id}_{record.forecast_index}",
                            "timestamp": record.timestamp,
                            "value": record.adjusted_value,
                            "isAnomalous": False,
                        }
                    ],
                },
            }
            adjustments.append(adjustment)

        # Update scenario structure
        if "Scenario" not in updated_scenario:
            updated_scenario["Scenario"] = {}

        updated_scenario["Scenario"]["adjustments"] = adjustments
        updated_scenario["Scenario"]["updatedAt"] = datetime.now().isoformat()
        updated_scenario["Scenario"]["status"] = "ADJUSTED"
        updated_scenario["Scenario"]["traceabilityMetrics"] = {
            "totalAdjustments": len(adjustments),
            "maxLineageDepth": (
                max([adj["lineageDepth"] for adj in adjustments]) if adjustments else 0
            ),
            "reversibleAdjustments": sum(
                1 for adj in adjustments if adj["isReversible"]
            ),
            "auditableAdjustments": sum(1 for adj in adjustments if adj["isAuditable"]),
        }

        return updated_scenario

    def _generate_adjustment_formula(self, record: AdjustmentRecord) -> str:
        """Generate formula representation of the adjustment"""
        if record.adjustment_type == "MULTIPLICATIVE":
            return f"value * {record.adjustment_factor:.4f}"
        elif record.adjustment_type == "ADDITIVE":
            return f"value + {record.adjustment_factor:.4f}"
        else:  # REPLACEMENT
            return f"value = {record.adjustment_factor:.4f}"
