"""Harbor 0.26.0 optional adapter package for KeelCI live early stopping.

All interactions with the optional ``harbor`` SDK are isolated inside this
subpackage via dynamic ``importlib.import_module`` loading so KeelCI's core
engine remains zero-dependency on Harbor and passes ``mypy --strict`` in
offline environments where ``harbor`` is not installed.
"""

from keelci.harbor.plugin import (
    AsyncHarborJobController,
    GateRunSummary,
    HarborDependencyError,
    HarborInfraError,
    KeelCIPlugin,
    LocalJobController,
    is_infra_exception,
    normalize_harbor_result_payload,
)
from keelci.harbor.regrade_bridge import (
    HarborRegradeRunner,
    RegradeInputError,
    RegradeIsolationResult,
    isolate_scorer_drift,
    load_duckdb_task_rewards,
    load_job_task_rewards,
)
from keelci.harbor.scheduler import (
    CounterfactualScheduler,
    CounterfactualScheduleResult,
    HarborCellRunner,
    SchedulerConfigError,
    generate_counterfactual_cells,
    map_lock_diff_to_axes,
    schedule_counterfactual_cells,
)

__all__ = [
    "AsyncHarborJobController",
    "CounterfactualScheduleResult",
    "CounterfactualScheduler",
    "GateRunSummary",
    "HarborCellRunner",
    "HarborDependencyError",
    "HarborInfraError",
    "HarborRegradeRunner",
    "KeelCIPlugin",
    "LocalJobController",
    "RegradeInputError",
    "RegradeIsolationResult",
    "SchedulerConfigError",
    "generate_counterfactual_cells",
    "is_infra_exception",
    "isolate_scorer_drift",
    "load_duckdb_task_rewards",
    "load_job_task_rewards",
    "map_lock_diff_to_axes",
    "normalize_harbor_result_payload",
    "schedule_counterfactual_cells",
]
