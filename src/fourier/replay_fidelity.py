"""Model-free native expert replay checks before learned-policy evaluation."""
import math


def audit_expert_replay(tasks, *, restore, command, step, measure, tolerance_m=.005):
    """Replay every fixed prefix and 25-command continuation, without resets inside it.

    Callbacks expose only simulator operations and recorded commands. No learned
    model or planner is needed. Every task is retained, including failed windows.
    ``measure`` returns physical EEF and object position errors at a recorded index.
    """
    if not math.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError('Positive finite replay tolerance required')
    records = []
    for task in tasks:
        start, goal = task['start'], task['goal_index']
        if start < 0 or goal != start + 25:
            raise ValueError('Expected a fixed 25-command replay window')
        restore(task)
        for index in range(start):
            step(command(task, index))
        prefix = measure(task, start)
        for index in range(start, goal):
            step(command(task, index))
        endpoint = measure(task, goal)
        values = [errors[key] for errors in (prefix, endpoint)
                  for key in ('object_position_error_m', 'eef_position_error_m')]
        passed = all(math.isfinite(value) and 0 <= value <= tolerance_m for value in values)
        records.append(dict(task=dict(task), prefix=prefix, endpoint=endpoint, passed=passed))
    return dict(passed=bool(records) and all(row['passed'] for row in records),
                tasks=len(records), failed_tasks=sum(not row['passed'] for row in records),
                tolerance_m=tolerance_m, records=records,
                policy_used=False, future_state_resets_used=False)
