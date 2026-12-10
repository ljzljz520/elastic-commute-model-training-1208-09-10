"""路巡派单助手（Road Patrol Dispatch Assistant）。

候选班次由指定检查点读档恢复的图模型对到站记录实时评分算出；
版本闸门只放行训练席位切换后当下生效的预测版本；队长在复核台账里
逐条批准/拒绝，只有批准的新任务进入路巡席收件队列，人工已结案班次
永久拦截且重复决策幂等。

公开入口：

- ``run_patrol_acceptance``：跑完整验收链路并写 ``var/patrol/acceptance.json``；
- ``server_state``：HTTP / UI 用的只读状态快照；
- ``PatrolEngine`` / ``PatrolBoard`` / ``VersionGate``：各环节可单独调用。
"""
from . import schema
from .schema import (
    ArrivalPlan,
    ArrivalContext,
    ARRIVAL_N,
    ARRIVAL_REC_SIZE,
    SIGNATURE_N,
    TOP_K,
    CORE_COUNT,
    FILTER_BUDGET_SEC,
    CONSISTENCY_TOL_SEC,
    SEVERE_DEVIATION_SEC,
    EFFECTIVE_MAP_VERSION,
    BASE_MAP_VERSION,
    shift_id,
    candidate_id,
    task_id_for_index,
    arrival_iso,
    predicted_delay_sec,
    build_delay_table,
)
from .dataset import (
    generate_arrivals,
    generate_field_signatures,
    load_field_signatures,
    verify_field_signature,
    read_arrival_record,
    ensure_patrol_data,
)
from .engine import (
    PatrolEngine,
    PatrolCheckpoint,
    ScanResult,
    load_patrol_checkpoint,
    select_from_checkpoint,
)
from .feed import PredictionReport, VersionGate, build_switch_feed
from .review import (
    PatrolBoard,
    ClosedCaseError,
    read_dispatch_inbox,
    reset_review_queue,
    STATUS_PENDING,
    STATUS_APPROVED,
    STATUS_REJECTED,
    STATUS_CLOSED,
    STATUS_ALREADY_CLOSED,
)
from .scenario import (
    run_patrol_acceptance,
    prepare_effective_model,
    check_signatures,
    patrol_checks,
    server_state,
)

__all__ = [
    "schema", "ArrivalPlan", "ArrivalContext",
    "ARRIVAL_N", "ARRIVAL_REC_SIZE", "SIGNATURE_N", "TOP_K", "CORE_COUNT",
    "FILTER_BUDGET_SEC", "CONSISTENCY_TOL_SEC", "SEVERE_DEVIATION_SEC",
    "EFFECTIVE_MAP_VERSION", "BASE_MAP_VERSION",
    "shift_id", "candidate_id", "task_id_for_index", "arrival_iso",
    "predicted_delay_sec", "build_delay_table",
    "generate_arrivals", "generate_field_signatures",
    "load_field_signatures", "verify_field_signature",
    "read_arrival_record", "ensure_patrol_data",
    "PatrolEngine", "PatrolCheckpoint", "ScanResult",
    "load_patrol_checkpoint", "select_from_checkpoint",
    "PredictionReport", "VersionGate", "build_switch_feed",
    "PatrolBoard", "ClosedCaseError", "read_dispatch_inbox",
    "reset_review_queue",
    "STATUS_PENDING", "STATUS_APPROVED", "STATUS_REJECTED",
    "STATUS_CLOSED", "STATUS_ALREADY_CLOSED",
    "run_patrol_acceptance", "prepare_effective_model",
    "check_signatures", "patrol_checks", "server_state",
]
