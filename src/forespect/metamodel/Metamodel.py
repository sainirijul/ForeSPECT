"""
Metamodel for ForeSPECT framework
"""

from pathlib import Path

from pyecore.ecore import (
    EAttribute,
    EBoolean,
    EClass,
    EDate,
    EEnum,
    EEnumLiteral,
    EFloat,
    EInt,
    ELong,
    EPackage,
    EReference,
    EString,
)
from pyecore.resources import URI, ResourceSet

rset = ResourceSet()
# Create the main metamodel package
forecasting_mm = EPackage(
    name="forecasting", nsURI="http://forecasting.metamodel/1.0", nsPrefix="fc"
)

# ============================================================================
# ENUMERATIONS
# ============================================================================

# Variable roles
variable_role_enum = EEnum(name="VariableRole")
variable_role_enum.eLiterals.extend(
    [
        EEnumLiteral(name="TARGET", value=0),
        EEnumLiteral(name="PREDICTOR", value=1),
        EEnumLiteral(name="EXOGENOUS", value=2),
    ]
)

# Model types
model_scope_enum = EEnum(name="ModelScope")
model_scope_enum.eLiterals.extend(
    [
        EEnumLiteral(name="LOCAL", value=0),
        EEnumLiteral(name="GLOBAL", value=1),
    ]
)

# Series types
series_type_enum = EEnum(name="SeriesType")
series_type_enum.eLiterals.extend(
    [
        EEnumLiteral(name="UNIVARIATE", value=0),
        EEnumLiteral(name="MULTIVARIATE", value=1),
    ]
)


# Forecasting Method Types
forecasting_method_enum = EEnum(name="ForecastingMethod")
forecasting_method_enum.eLiterals.extend(
    [
        EEnumLiteral(name="ARIMA", value=0),
        EEnumLiteral(name="EXPONENTIAL_SMOOTHING", value=1),
        EEnumLiteral(name="LINEAR_REGRESSION", value=2),
        EEnumLiteral(name="NEURAL_NETWORK", value=3),
        EEnumLiteral(name="RANDOM_FOREST", value=4),
        EEnumLiteral(name="SEASONAL_DECOMPOSITION", value=5),
        EEnumLiteral(name="PROPHET", value=6),
        EEnumLiteral(name="VECTOR_AUTOREGRESSIVE", value=7),
        EEnumLiteral(name="ENSEMBLE", value=8),
        EEnumLiteral(name="CUSTOM", value=9),
    ]
)

# Adjustment Types
adjustment_type_enum = EEnum(name="AdjustmentType")
adjustment_type_enum.eLiterals.extend(
    [
        EEnumLiteral(name="MULTIPLICATIVE", value=0),
        EEnumLiteral(name="ADDITIVE", value=1),
        EEnumLiteral(name="REPLACEMENT", value=2),
        EEnumLiteral(name="SMOOTHING", value=3),
        EEnumLiteral(name="SEASONAL", value=4),
        EEnumLiteral(name="TREND", value=5),
        EEnumLiteral(name="OUTLIER_REMOVAL", value=6),
        EEnumLiteral(name="BUSINESS_RULE", value=7),
    ]
)


# Granularity Types
adjustment_impact_direction_enum = EEnum(name="AdjustmentImpactDirection")
adjustment_impact_direction_enum.eLiterals.extend(
    [
        EEnumLiteral(name="POSITIVE", value=0),
        EEnumLiteral(name="NEGATIVE", value=1),
        EEnumLiteral(name="NEUTRAL", value=2),
    ]
)


# Granularity Types
granularity_enum = EEnum(name="Granularity")
granularity_enum.eLiterals.extend(
    [
        EEnumLiteral(name="DAILY", value=0),
        EEnumLiteral(name="WEEKLY", value=1),
        EEnumLiteral(name="MONTHLY", value=2),
        EEnumLiteral(name="QUARTERLY", value=3),
        EEnumLiteral(name="YEARLY", value=4),
        EEnumLiteral(name="HOURLY", value=5),
        EEnumLiteral(name="CUSTOM", value=6),
    ]
)


# Horizon
horizon_type_enum = EEnum(name="Horizon")
horizon_type_enum.eLiterals.extend(
    [
        EEnumLiteral(name="TRAINING", value=0),
        EEnumLiteral(name="VALIDATION", value=1),
        EEnumLiteral(name="TESTING", value=2),
    ]
)

# Scenario Status
scenario_status_enum = EEnum(name="ScenarioStatus")
scenario_status_enum.eLiterals.extend(
    [
        EEnumLiteral(name="DRAFT", value=0),
        EEnumLiteral(name="VALIDATED", value=1),
        EEnumLiteral(name="EXECUTED", value=2),
        EEnumLiteral(name="ARCHIVED", value=3),
        EEnumLiteral(name="FAILED", value=4),
    ]
)

# Add enums to package
forecasting_mm.eClassifiers.extend(
    [
        variable_role_enum,
        model_scope_enum,
        series_type_enum,
        forecasting_method_enum,
        adjustment_type_enum,
        granularity_enum,
        scenario_status_enum,
        horizon_type_enum,
        adjustment_impact_direction_enum,
    ]
)

# ============================================================================
# ABSTRACT CLASSES AND INTERFACES
# ============================================================================

# Base Entity with common attributes
entity_class = EClass(name="Entity", abstract=True)
entity_class.eStructuralFeatures.extend(
    [
        EAttribute(name="id", eType=EString),
        EAttribute(name="name", eType=EString),
        EAttribute(name="description", eType=EString),
        EAttribute(name="createdAt", eType=EDate),
        EAttribute(name="updatedAt", eType=EDate),
        EAttribute(name="version", eType=EString),
        EAttribute(name="tags", eType=EString, upperBound=-1),
    ]
)

traceable_interface = EClass(name="Traceable", interface=True)
traceable_interface.eStructuralFeatures.extend(
    [
        EAttribute(name="traceID", eType=EString),
        EAttribute(
            name="parentTraceID", eType=EString
        ),  # Reference to parent in trace chain
        EAttribute(name="depthLevel", eType=EInt),  # Depth in the trace hierarchy
        EAttribute(name="createdAt", eType=EDate),
    ]
)

# Validatable interface
validatable_interface = EClass(name="Validatable", interface=True)

# ============================================================================
# CORE DOMAIN CLASSES
# ============================================================================


# Traceability Node - extends traceable interface with child management
traceability_node_class = EClass(name="TraceabilityNode")
traceability_node_class.eSuperTypes.append(traceable_interface)
traceability_node_class.eStructuralFeatures.extend(
    [
        EAttribute(name="childrenTraceIDs", eType=EString, upperBound=-1),
        EAttribute(name="nodeType", eType=EString),
        EAttribute(name="isReversible", eType=EBoolean),
    ]
)


# Variable
variable_class = EClass("Variable")
variable_class.eStructuralFeatures.extend(
    [
        EAttribute(name="id", eType=EString),
        EAttribute(name="name", eType=EString),
        EAttribute("role", variable_role_enum),
        EAttribute("dataType", EString),
        EAttribute("startDate", EDate),
        EAttribute("endDate", EDate),
        EAttribute("dataQualityScore", EFloat),
        EAttribute("hasGaps", EBoolean),
        EAttribute("gapPercentage", EFloat),
    ]
)


# Time Series Data
time_series_class = EClass("TimeSeriesProfile")
time_series_class.eSuperTypes.append(entity_class)
time_series_class.eStructuralFeatures.extend(
    [
        EAttribute("sourceSystem", EString),
        EAttribute("granularity", granularity_enum),
        EAttribute(name="seriesType", eType=series_type_enum),
        EAttribute("dataLocation", EString),
        EReference(
            "variables", variable_class, containment=True, lowerBound=0, upperBound=-1
        ),
    ]
)


# Data Point
data_point_class = EClass(name="DataPoint")
data_point_class.eStructuralFeatures.extend(
    [
        EAttribute(name="id", eType=EString),
        EAttribute(name="timestamp", eType=EDate),
        EAttribute(name="value", eType=EFloat),
        EAttribute(name="isAnomalous", eType=EBoolean),
    ]
)


# Forecasting Model
forecasting_model_class = EClass(name="ForecastingModel")
forecasting_model_class.eSuperTypes.append(entity_class)
forecasting_model_class.eStructuralFeatures.extend(
    [
        EAttribute(name="scope", eType=model_scope_enum),
        EAttribute(name="method", eType=forecasting_method_enum),
        EAttribute(name="hyperparameters", eType=EString, upperBound=-1),
    ]
)


# Time Range for adjustments
time_range_class = EClass(name="TimeRange")
time_range_class.eStructuralFeatures.extend(
    [
        EAttribute(name="startDate", eType=EDate),
        EAttribute(name="endDate", eType=EDate),
        EAttribute(name="specificDates", eType=EDate, upperBound=-1),
        EAttribute(name="daysOfWeek", eType=EInt, upperBound=-1),
        EAttribute(name="monthsOfYear", eType=EInt, upperBound=-1),
        EAttribute(name="pattern", eType=EString),  # cron-like pattern
    ]
)


# Adjustment
adjustment_class = EClass(name="Adjustment")
adjustment_class.eSuperTypes.extend([entity_class, traceable_interface])
adjustment_class.eStructuralFeatures.extend(
    [
        EAttribute(name="adjustmentType", eType=adjustment_type_enum),
        EAttribute(name="forecastIndex", eType=EInt),
        EAttribute(name="originalValue", eType=EFloat),
        EAttribute(name="adjustedValue", eType=EFloat),
        EAttribute(name="adjustmentFactor", eType=EFloat),
        EAttribute(name="impactDirection", eType=adjustment_impact_direction_enum),
        EAttribute(name="rationale", eType=EString),
        EAttribute(name="appliedBy", eType=EString),
        EAttribute(name="appliedAt", eType=EDate),
        EAttribute(name="isReversible", eType=EBoolean),
        EReference(name="variables", eType=variable_class, lowerBound=0, upperBound=1),
        EReference(
            name="traceabilityNode",
            eType=traceability_node_class,
            containment=True,
            lowerBound=1,
            upperBound=1,
        ),
        EReference(
            name="timeRange",
            containment=True,
            eType=time_range_class,
            lowerBound=0,
            upperBound=-1,
        ),
        EReference(
            name="dependencies", eType=adjustment_class, lowerBound=0, upperBound=-1
        ),
    ]
)


# Horizon
horizon_class = EClass(name="Horizon")
horizon_class.eStructuralFeatures.extend(
    [
        EAttribute(name="horizonType", eType=horizon_type_enum),
        EAttribute(name="startDate", eType=EDate),
        EAttribute(name="endDate", eType=EDate),
    ]
)


# Forecast Point
forecast_point_class = EClass(name="ForecastPoint")
forecast_point_class.eStructuralFeatures.extend(
    [
        EAttribute(name="timestamp", eType=EDate),
        EAttribute(name="predictedValue", eType=EFloat),
        EAttribute(name="lowerBound", eType=EFloat),
        EAttribute(name="upperBound", eType=EFloat),
        EAttribute(name="confidence", eType=EFloat),
    ]
)


# Forecasting Results
forecasting_results_class = EClass(name="ForecastingResults")
forecasting_results_class.eSuperTypes.append(entity_class)
forecasting_results_class.eStructuralFeatures.extend(
    [
        EAttribute(name="executionTime", eType=EDate),
        EAttribute(name="executionDuration", eType=ELong),
        EAttribute(name="confidenceLevel", eType=EFloat),
        EReference(
            name="forecastPoints",
            containment=True,
            eType=forecast_point_class,
            lowerBound=0,
            upperBound=-1,
        ),
    ]
)


# Scenario
scenario_class = EClass(name="Scenario")
scenario_class.eSuperTypes.extend([entity_class])
scenario_class.eStructuralFeatures.extend(
    [
        EAttribute(name="status", eType=scenario_status_enum),
        EAttribute(name="priority", eType=EInt),
        EAttribute(name="owner", eType=EString),
        EAttribute(name="confidenceLevel", eType=EFloat),
        EAttribute(name="resultsLocation", eType=EString),
        EReference(name="horizon", eType=horizon_class, lowerBound=0, upperBound=-1),
        EReference(
            name="forecastingResults",
            eType=forecasting_results_class,
            containment=True,
            upperBound=-1,
        ),
        EReference(name="variables", eType=variable_class, lowerBound=0, upperBound=-1),
        EReference(
            name="baseTimeSeries", eType=time_series_class, lowerBound=1, upperBound=-1
        ),
        EReference(
            name="forecastingModel",
            eType=forecasting_model_class,
            lowerBound=1,
            upperBound=-1,
        ),
        EReference(
            name="adjustments",
            eType=adjustment_class,
            containment=True,
            lowerBound=0,
            upperBound=-1,
        ),
        EReference(
            name="dependencies", eType=scenario_class, lowerBound=0, upperBound=-1
        ),
    ]
)


# ============================================================================
# ADD ALL CLASSES TO PACKAGE
# ============================================================================

forecasting_mm.eClassifiers.extend(
    [
        entity_class,
        traceable_interface,
        validatable_interface,
        time_series_class,
        data_point_class,
        forecasting_model_class,
        adjustment_class,
        traceability_node_class,
        time_range_class,
        scenario_class,
        forecasting_results_class,
        forecast_point_class,
    ]
)


artefacts_dir = Path("src/../documentation/artefacts/metamodel.ecore")
res = rset.create_resource(URI(f"{artefacts_dir}"))
res.append(forecasting_mm)
res.save()
