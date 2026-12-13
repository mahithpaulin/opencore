from __future__ import annotations

import hashlib
import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from agent.config import AppConfig
from agent.domain import Notification, new_id, utc_now


IMPORTANT_SEVERITIES = frozenset({"important", "critical", "error", "fatal", "high"})
DEDUPLICATION_WINDOW = timedelta(hours=24)


@dataclass(frozen=True, slots=True)
class DeliveryResult:
    adapter: str
    success: bool
    delivered: bool
    deduplicated: bool = False
    skipped: bool = False
    error: str | None = None


class NotificationAdapter(ABC):
    name = "adapter"
    external = False

    @abstractmethod
    def send(self, notification: Notification) -> bool:
        raise NotImplementedError


class ConsoleNotificationAdapter(NotificationAdapter):
    name = "console"

    def send(self, notification: Notification) -> bool:
        print(f"[{notification.severity}] {notification.title}")
        if notification.body:
            print(notification.body)
        return True


class FileNotificationAdapter(NotificationAdapter):
    name = "file"

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def send(self, notification: Notification) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(notification.to_dict())
        payload["delivered_at"] = utc_now()
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass
        return True


class WebhookNotificationAdapter(NotificationAdapter):
    name = "webhook"
    external = True

    def __init__(
        self,
        url: str,
        allowed: bool = False,
        timeout_seconds: float = 5,
        opener: Callable[..., Any] = urlopen,
    ) -> None:
        self.url = url
        self.allowed = allowed
        self.timeout_seconds = timeout_seconds
        self.opener = opener

    def _valid_url(self) -> bool:
        try:
            parsed = urlsplit(self.url)
        except ValueError:
            return False
        return parsed.scheme.lower() in {"http", "https"} and bool(parsed.hostname)

    def send(self, notification: Notification) -> bool:
        if not self.allowed or not self._valid_url():
            return False
        payload = json.dumps(notification.to_dict(), sort_keys=True).encode("utf-8")
        request = Request(
            self.url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        response = None
        try:
            response = self.opener(request, timeout=self.timeout_seconds)
            status = int(getattr(response, "status", getattr(response, "code", 200)))
            return 200 <= status < 300
        except (OSError, TimeoutError, ValueError):
            return False
        finally:
            if response is not None:
                try:
                    response.close()
                except OSError:
                    pass


class NotificationService:
    def __init__(
        self,
        config: AppConfig | None = None,
        adapters: Iterable[NotificationAdapter] | None = None,
        important_only: bool = True,
        allow_webhook: bool = False,
        file_path: Path | str | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.config = config
        self.important_only = important_only
        self.allow_webhook = allow_webhook
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self._last_delivery: dict[str, datetime] = {}
        notification_config = config.notifications if config is not None else {}
        configured_file = file_path or notification_config.get("file_path") or notification_config.get("file")
        if configured_file is None and config is not None:
            configured_file = config.root / "reports" / "notifications.jsonl"
        if adapters is None:
            self.adapters: list[NotificationAdapter] = [ConsoleNotificationAdapter()]
            if configured_file is not None:
                self.adapters.append(FileNotificationAdapter(configured_file))
            webhook_config = notification_config.get("webhook", {})
            webhook_url = notification_config.get("webhook_url") or (
                webhook_config.get("url") if isinstance(webhook_config, dict) else None
            )
            if self.allow_webhook and webhook_url:
                self.adapters.append(WebhookNotificationAdapter(str(webhook_url), allowed=True))
        else:
            self.adapters = list(adapters)
        if self.allow_webhook:
            for adapter in self.adapters:
                if isinstance(adapter, WebhookNotificationAdapter):
                    adapter.allowed = True

    def _now(self) -> datetime:
        value = self.clock()
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @staticmethod
    def is_important(notification: Notification) -> bool:
        return notification.severity.strip().lower() in IMPORTANT_SEVERITIES

    @staticmethod
    def _deduplication_key(notification: Notification, explicit_key: str | None) -> str:
        if explicit_key:
            return explicit_key
        value = "\x00".join(
            (
                notification.kind,
                notification.severity.lower(),
                notification.title,
                notification.body,
            )
        )
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def notify(
        self,
        notification: Notification | None = None,
        kind: str = "info",
        severity: str = "important",
        title: str = "",
        body: str = "",
        dedupe_key: str | None = None,
    ) -> list[DeliveryResult]:
        if notification is None:
            notification = Notification(
                id=new_id("notification"),
                kind=kind,
                severity=severity,
                title=title,
                body=body,
            )
        if self.important_only and not self.is_important(notification):
            return []
        now = self._now()
        key = self._deduplication_key(notification, dedupe_key)
        previous = self._last_delivery.get(key)
        if previous is not None:
            age = now - previous
            if timedelta(0) <= age < DEDUPLICATION_WINDOW:
                return [
                    DeliveryResult(
                        adapter=adapter.name,
                        success=True,
                        delivered=False,
                        deduplicated=True,
                        skipped=True,
                    )
                    for adapter in self.adapters
                ]
        results: list[DeliveryResult] = []
        delivered = False
        for adapter in self.adapters:
            if adapter.external and not self.allow_webhook:
                results.append(
                    DeliveryResult(
                        adapter=adapter.name,
                        success=False,
                        delivered=False,
                        skipped=True,
                        error="external delivery is disabled",
                    )
                )
                continue
            try:
                success = bool(adapter.send(notification))
            except Exception as exc:
                results.append(
                    DeliveryResult(
                        adapter=adapter.name,
                        success=False,
                        delivered=False,
                        error=f"delivery failed: {type(exc).__name__}",
                    )
                )
                continue
            delivered = delivered or success
            results.append(
                DeliveryResult(
                    adapter=adapter.name,
                    success=success,
                    delivered=success,
                    error=None if success else "adapter rejected delivery",
                )
            )
        if delivered:
            self._last_delivery[key] = now
        return results

    def send(
        self,
        notification: Notification | None = None,
        kind: str = "info",
        severity: str = "important",
        title: str = "",
        body: str = "",
        dedupe_key: str | None = None,
    ) -> list[DeliveryResult]:
        return self.notify(notification, kind, severity, title, body, dedupe_key)

    def deliver(
        self,
        notification: Notification | None = None,
        kind: str = "info",
        severity: str = "important",
        title: str = "",
        body: str = "",
        dedupe_key: str | None = None,
    ) -> list[DeliveryResult]:
        return self.notify(notification, kind, severity, title, body, dedupe_key)
