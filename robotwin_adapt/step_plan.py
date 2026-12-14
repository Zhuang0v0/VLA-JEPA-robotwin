"""Resolve the number of optimizer updates before any I/O or distributed setup."""
from pathlib import Path


def resolve_settings(settings, args):
    offset = settings.get('schedule_step_offset', 0)
    if type(offset) is not int or offset < 0:
        raise ValueError('schedule_step_offset must be a nonnegative integer')
    if args.max_steps is not None:
        settings.max_steps = args.max_steps
    if type(settings.max_steps) is not int or settings.max_steps <= 0:
        raise ValueError('max_steps must be a positive integer')
    end = offset + settings.max_steps
    if args.schedule_total_steps is not None:
        settings.schedule_total_steps = args.schedule_total_steps
    elif args.max_steps is not None or 'schedule_total_steps' not in settings:
        # Even with an archived numeric 60k schedule, the single CLI override wins.
        settings.schedule_total_steps = end
    total = settings.schedule_total_steps
    if type(total) is not int or total < end:
        raise ValueError('schedule_total_steps must be an integer covering offset + max_steps')
    if args.output is not None:
        if not args.output.strip():
            raise ValueError('Provide a nonempty output directory')
        settings.output = args.output
    path = Path(settings.output)
    if args.preflight_only:
        settings.output = str(path.with_name(path.name + '-preflight'))
    elif args.benchmark_updates:
        settings.output = str(path.with_name(path.name + '-benchmark'))
    return settings
