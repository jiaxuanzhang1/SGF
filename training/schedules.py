"""All step counts refer to completed optimizer updates, not microbatches."""
import math

from torch.optim.lr_scheduler import LambdaLR


def validate_boosting(config):
    if not 1 <= config.max_scales <= 7:
        raise ValueError("max_scales must be between 1 and 7.")
    if not config.enabled:
        return
    points = list(config.points)
    if not points or points[0].start_step != 0:
        raise ValueError("Hierarchical boosting must start at update 0.")
    previous_step, previous_scales = -1, 0
    for point in points:
        if point.start_step <= previous_step or not previous_scales <= point.scales <= config.max_scales:
            raise ValueError("Boosting steps must increase and scale counts must not decrease.")
        if point.scales < 1:
            raise ValueError("At least one active scale is required.")
        previous_step, previous_scales = point.start_step, point.scales
    if previous_scales != config.max_scales:
        raise ValueError("The final boosting point must reach max_scales.")


def active_scales(config, completed_updates):
    if not config.enabled:
        return int(config.max_scales)
    result = int(config.points[0].scales)
    for point in config.points:
        if completed_updates < point.start_step:
            break
        result = int(point.scales)
    return result


def validate_save_schedule(default_interval, rules):
    if default_interval < 0:
        raise ValueError("Checkpoint interval must be nonnegative (0 disables periodic saving).")
    for rule in rules:
        if rule.start_step < 0 or rule.every_steps <= 0:
            raise ValueError("Checkpoint rules need start_step >= 0 and every_steps > 0.")
        end = rule.get("end_step")
        if end is not None and end < rule.start_step:
            raise ValueError("Checkpoint end_step must not precede start_step.")


def should_save(step, default_interval, rules):
    if step <= 0:
        return False
    start, interval = 0, default_interval
    # Inclusive bounds, with the last matching rule taking precedence.
    for rule in sorted(rules, key=lambda item: item.start_step):
        end = rule.get("end_step")
        if rule.start_step <= step and (end is None or step <= end):
            start, interval = rule.start_step, rule.every_steps
    return interval > 0 and (step - start) % interval == 0


def cosine_scheduler(optimizer, warmup, total, floor=0.0):
    def factor(step):
        if step < warmup:
            return step / max(1, warmup)
        progress = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
        return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2
    return LambdaLR(optimizer, factor)
