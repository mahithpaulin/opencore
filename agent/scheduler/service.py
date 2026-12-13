from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Iterable

from agent.config import AppConfig, Schedule, ScheduleWindow


@dataclass(frozen=True, slots=True)
class ShiftContext:
    expected_shift: int
    actual_shift: int
    delayed: bool
    deadline: datetime
    window: ScheduleWindow


def _clock_minutes(value: str) -> int:
    try:
        hour_text, minute_text = value.split(":", 1)
        hour = int(hour_text)
        minute = int(minute_text)
    except (AttributeError, ValueError) as exc:
        raise ValueError(f"invalid UTC clock value: {value}") from exc
    if not 0 <= hour <= 24 or not 0 <= minute <= 59 or hour == 24 and minute != 0:
        raise ValueError(f"invalid UTC clock value: {value}")
    return hour * 60 + minute


def _as_utc(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class SchedulerService:
    def __init__(self, config: AppConfig | Schedule) -> None:
        schedule = config.schedule if isinstance(config, AppConfig) else config
        if schedule.timezone.upper() != "UTC":
            raise ValueError("schedule timezone must be UTC")
        if not schedule.windows:
            raise ValueError("schedule must contain at least one window")
        windows = sorted(schedule.windows, key=lambda window: _clock_minutes(window.start))
        for window in windows:
            start = _clock_minutes(window.start)
            end = _clock_minutes(window.end)
            if start >= end:
                raise ValueError(f"invalid shift window: {window.id}")
            if window.max_runtime_minutes <= 0:
                raise ValueError(f"invalid shift runtime: {window.id}")
            if window.safety_margin_minutes < 0:
                raise ValueError(f"invalid shift safety margin: {window.id}")
        self.schedule = schedule
        self.windows = tuple(windows)
        self.recovery_grace_minutes = max(0, schedule.recovery_grace_minutes)

    @classmethod
    def from_config(cls, config: AppConfig | Schedule) -> SchedulerService:
        return cls(config)

    def _bounds(self, window: ScheduleWindow, day: date) -> tuple[datetime, datetime]:
        midnight = datetime.combine(day, time.min, tzinfo=timezone.utc)
        start = midnight + timedelta(minutes=_clock_minutes(window.start))
        end = midnight + timedelta(minutes=_clock_minutes(window.end))
        return start, end

    def _window_at(self, moment: datetime) -> ScheduleWindow | None:
        day = moment.date()
        for window in self.windows:
            start, end = self._bounds(window, day)
            if start <= moment < end:
                return window
        return None

    def _previous_window_with_end(
        self,
        moment: datetime,
    ) -> tuple[ScheduleWindow, datetime] | None:
        today = moment.date()
        candidates: list[tuple[datetime, ScheduleWindow]] = []
        for day in (today - timedelta(days=1), today):
            for window in self.windows:
                _, end = self._bounds(window, day)
                if end <= moment:
                    candidates.append((end, window))
        if not candidates:
            return None
        end, window = max(candidates, key=lambda item: item[0])
        return window, end

    def _previous_window(self, moment: datetime) -> ScheduleWindow | None:
        previous = self._previous_window_with_end(moment)
        return previous[0] if previous else None

    def _next_window(self, moment: datetime) -> ScheduleWindow | None:
        today = moment.date()
        candidates: list[tuple[datetime, ScheduleWindow]] = []
        for day in (today, today + timedelta(days=1)):
            for window in self.windows:
                start, _ = self._bounds(window, day)
                if start > moment:
                    candidates.append((start, window))
        if not candidates:
            return None
        return min(candidates, key=lambda item: item[0])[1]

    def _window_by_id(self, shift: int) -> ScheduleWindow:
        for window in self.windows:
            if window.id == shift:
                return window
        raise ValueError(f"unknown shift: {shift}")

    def current_window(self, now: datetime | None = None) -> ScheduleWindow | None:
        return self._window_at(_as_utc(now))

    def detect_current_window(self, now: datetime | None = None) -> ScheduleWindow | None:
        return self.current_window(now)

    def current_shift(self, now: datetime | None = None) -> int | None:
        window = self.current_window(now)
        return window.id if window else None

    def detect_current_shift(self, now: datetime | None = None) -> int | None:
        return self.current_shift(now)

    def get_current_shift(self, now: datetime | None = None) -> int | None:
        return self.current_shift(now)

    def resolve_expected_shift(
        self,
        now: datetime | None = None,
        scheduled_at: datetime | None = None,
    ) -> int:
        anchor = _as_utc(scheduled_at) if scheduled_at is not None else _as_utc(now)
        if scheduled_at is not None:
            scheduled_window = self._window_at(anchor)
            if scheduled_window:
                return scheduled_window.id
            previous = self._previous_window_with_end(anchor)
            if previous:
                _, previous_end = previous
                if anchor < previous_end + timedelta(minutes=self.recovery_grace_minutes):
                    return previous[0].id
            upcoming = self._next_window(anchor)
            return upcoming.id if upcoming else self.windows[-1].id
        previous = self._previous_window_with_end(anchor)
        if previous:
            previous_window, previous_end = previous
            if anchor < previous_end + timedelta(minutes=self.recovery_grace_minutes):
                return previous_window.id
        current = self.current_window(anchor)
        if current:
            return current.id
        upcoming = self._next_window(anchor)
        return upcoming.id if upcoming else self.windows[-1].id

    def get_expected_shift(self, now: datetime | None = None) -> int:
        return self.resolve_expected_shift(now)

    def _deadline_bounds(
        self,
        window: ScheduleWindow,
        moment: datetime,
    ) -> tuple[datetime, datetime]:
        start, end = self._bounds(window, moment.date())
        if moment < start:
            return self._bounds(window, moment.date() - timedelta(days=1))
        return start, end

    def safe_deadline(
        self,
        window: ScheduleWindow,
        now: datetime | None = None,
        recovering: bool = False,
    ) -> datetime:
        moment = _as_utc(now)
        start, end = self._deadline_bounds(window, moment)
        runtime_end = start + timedelta(minutes=window.max_runtime_minutes)
        normal_end = max(
            start,
            min(end, runtime_end, end - timedelta(minutes=window.safety_margin_minutes)),
        )
        if not recovering:
            return normal_end
        recovery_end = min(
            end + timedelta(minutes=self.recovery_grace_minutes),
            runtime_end + timedelta(minutes=self.recovery_grace_minutes),
        )
        return recovery_end

    def get_safe_deadline(
        self,
        window: ScheduleWindow,
        now: datetime | None = None,
        recovering: bool = False,
    ) -> datetime:
        return self.safe_deadline(window, now, recovering)

    def resolve_shift(
        self,
        now: datetime | None = None,
        expected_shift: int | None = None,
        actual_shift: int | None = None,
        scheduled_at: datetime | None = None,
    ) -> ShiftContext:
        moment = _as_utc(now)
        expected = (
            expected_shift
            if expected_shift is not None
            else self.resolve_expected_shift(moment, scheduled_at)
        )
        current = self.current_window(moment)
        actual = actual_shift if actual_shift is not None else (current.id if current else expected)
        expected_window = self._window_by_id(expected)
        actual_window = self._window_by_id(actual)
        _, expected_end = self._deadline_bounds(expected_window, moment)
        actual_start, _ = self._deadline_bounds(actual_window, moment)
        recovering = expected_end <= moment < expected_end + timedelta(
            minutes=self.recovery_grace_minutes
        )
        delayed = expected != actual or moment > actual_start or recovering
        deadline_window = expected_window if recovering else actual_window
        deadline = self.safe_deadline(deadline_window, moment, recovering=recovering)
        return ShiftContext(
            expected_shift=expected,
            actual_shift=actual,
            delayed=delayed,
            deadline=deadline,
            window=actual_window,
        )

    def shift_context(
        self,
        now: datetime | None = None,
        expected_shift: int | None = None,
        actual_shift: int | None = None,
        scheduled_at: datetime | None = None,
    ) -> ShiftContext:
        return self.resolve_shift(now, expected_shift, actual_shift, scheduled_at)

    def contexts(self, moments: Iterable[datetime]) -> list[ShiftContext]:
        return [self.resolve_shift(moment) for moment in moments]


Scheduler = SchedulerService
