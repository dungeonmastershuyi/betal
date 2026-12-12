"""Timestamped progress for a scoring or NNUE training run."""

from datetime import datetime, timedelta
from pathlib import Path
from time import monotonic


class ProgressLog:
    """Write to stdout and optionally append to a log file, flushing each line."""

    def __init__(self, path: Path | str | None = None, interval_seconds: float = 5):
        self.path = Path(path) if path is not None else None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.interval = interval_seconds
        self.stage = None
        self.started = self.last_report = 0.0
        self.initial_positions = 0

    @classmethod
    def from_cli(cls, path: Path | None, protected_paths):
        """Prevent an append log from overwriting a run's inputs or output."""
        if path is None:
            return None
        for other in protected_paths:
            if other is None:
                continue
            if path.resolve() == other.resolve() or (
                path.exists() and other.exists() and path.samefile(other)
            ):
                raise ValueError("the log file must be separate from the inputs and output")
        return cls(path)

    def write(self, message: str) -> None:
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        line = f"{timestamp}  {message}"
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as stream:
                print(line, file=stream)
        print(line, flush=True)

    def failure(self, stage: str, error: Exception) -> None:
        try:
            self.write(f"{stage} failed: {error}")
        except OSError:
            pass  # The CLI still reports the original error when the log itself is unwritable.

    def update(self, stage: str, positions: int, *, total: int | None = None,
               details: str = "", force: bool = False) -> None:
        """Start each stage at its current count (zero on a fresh run).

        A resumed stage estimates throughput from work done since resuming.
        Use force=True to emit its final count even inside the reporting interval.
        """
        now = monotonic()
        if stage != self.stage:
            self.stage = stage
            self.started = now
            self.initial_positions = positions
        elif not force and now - self.last_report < self.interval:
            return
        self.last_report = now
        elapsed = now - self.started
        count = f"{positions:,}/{total:,}" if total is not None else f"{positions:,}"
        fields = [stage, f"{count} positions", f"elapsed {timedelta(seconds=int(elapsed))}"]
        if elapsed > 0 and positions > self.initial_positions:
            rate = (positions - self.initial_positions) / elapsed
            fields.append(f"{rate:.1f} positions/s")
            if total is not None:
                seconds_left = max(0, (total - positions) / rate)
                fields.append(f"ETA {timedelta(seconds=round(seconds_left))}")
        if details:
            fields.append(details)
        self.write(" | ".join(fields))
