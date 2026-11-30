from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

__all__ = [
    "CacheConfig",
    "CircuitBreakerConfig",
    "Config",
    "ConfigError",
    "HttpPoolConfig",
    "KeyConfig",
    "LoggingConfig",
    "ModelRoute",
    "PricingConfig",
    "ProviderConfig",
    "RedisConfig",
    "ServerConfig",
    "StorageConfig",
    "UpstreamTimeouts",
    "load_config",
    "summarize_config",
]

ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(RuntimeError):
    """Raised when the configuration cannot be read, substituted or validated."""


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class UpstreamTimeouts(StrictModel):
    connect: float = Field(default=5.0, gt=0)
    read: float = Field(default=120.0, gt=0)
    write: float = Field(default=30.0, gt=0)
    pool: float = Field(default=5.0, gt=0)


class HttpPoolConfig(StrictModel):
    max_connections: int = Field(default=200, ge=1)
    max_keepalive_connections: int = Field(default=50, ge=0)


class ServerConfig(StrictModel):
    host: str = "0.0.0.0"
    port: int = Field(default=8080, ge=1, le=65535)
    shutdown_timeout_seconds: float = Field(default=20.0, gt=0)
    timeouts: UpstreamTimeouts = Field(default_factory=UpstreamTimeouts)
    pool: HttpPoolConfig = Field(default_factory=HttpPoolConfig)


class RedisConfig(StrictModel):
    url: SecretStr
    prefix: str = "tokengate"
    socket_timeout_seconds: float = Field(default=2.0, gt=0)
    state_ttl_seconds: int = Field(default=86400, ge=60)


class StorageConfig(StrictModel):
    backend: Literal["memory", "redis"] = "memory"
    redis: RedisConfig | None = None

    @model_validator(mode="after")
    def _require_redis_settings(self) -> Self:
        if self.backend == "redis" and self.redis is None:
            raise ValueError("storage.redis is required when storage.backend is 'redis'")
        return self


class LoggingConfig(StrictModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    format: Literal["json", "text"] = "json"


class CacheConfig(StrictModel):
    enabled: bool = True
    ttl_seconds: float = Field(default=300.0, gt=0)
    max_entries: int = Field(default=1024, ge=1)


class CircuitBreakerConfig(StrictModel):
    failure_threshold: int = Field(default=3, ge=1)
    failure_ratio: float = Field(default=0.5, gt=0, le=1)
    min_requests: int = Field(default=5, ge=1)
    window_seconds: float = Field(default=30.0, gt=0)
    cooldown_seconds: float = Field(default=15.0, gt=0)


class PricingConfig(StrictModel):
    input_per_1m: float = Field(default=0.0, ge=0)
    output_per_1m: float = Field(default=0.0, ge=0)

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.input_per_1m + completion_tokens * self.output_per_1m
        ) / 1_000_000.0


class KeyConfig(StrictModel):
    id: str = Field(min_length=1)
    key: SecretStr
    rpm: int = Field(gt=0)
    tpm: int = Field(gt=0)
    daily_cost_usd: float | None = Field(default=None, ge=0)
    total_cost_usd: float | None = Field(default=None, ge=0)


class ProviderConfig(StrictModel):
    name: str = Field(min_length=1)
    base_url: str
    api_key: SecretStr
    inject_stream_options: bool = True
    timeout_seconds: float | None = Field(default=None, gt=0)
    headers: dict[str, SecretStr] = Field(default_factory=dict)
    max_error_body_bytes: int = Field(default=65536, ge=1024)

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        return value.rstrip("/")


class ModelRoute(StrictModel):
    providers: list[str] = Field(min_length=1)
    pricing: PricingConfig = Field(default_factory=PricingConfig)
    default_max_tokens: int = Field(default=1024, gt=0)
    owned_by: str = "tokengate"


class Config(StrictModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    circuit_breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)
    keys: list[KeyConfig] = Field(min_length=1)
    providers: list[ProviderConfig] = Field(min_length=1)
    models: dict[str, ModelRoute] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_references(self) -> Self:
        provider_names = [provider.name for provider in self.providers]
        if len(provider_names) != len(set(provider_names)):
            raise ValueError("provider names must be unique")
        key_ids = [key.id for key in self.keys]
        if len(key_ids) != len(set(key_ids)):
            raise ValueError("key ids must be unique")
        known = set(provider_names)
        for alias, route in self.models.items():
            unknown = sorted(set(route.providers) - known)
            if unknown:
                joined = ", ".join(unknown)
                raise ValueError(f"model '{alias}' references unknown providers: {joined}")
        return self

    def provider(self, name: str) -> ProviderConfig:
        for provider in self.providers:
            if provider.name == name:
                return provider
        raise KeyError(name)


def _substitute_env(value: Any, path: str, missing: list[str]) -> Any:
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            raw = os.environ.get(name)
            if raw is None:
                missing.append(f"{name} (at {path or 'root'})")
                return ""
            return raw

        return ENV_PATTERN.sub(replace, value)
    if isinstance(value, dict):
        return {key: _substitute_env(item, f"{path}.{key}", missing) for key, item in value.items()}
    if isinstance(value, list):
        return [
            _substitute_env(item, f"{path}[{index}]", missing) for index, item in enumerate(value)
        ]
    return value


def _format_validation_error(error: ValidationError) -> str:
    lines = []
    for detail in error.errors(include_input=False, include_url=False):
        location = ".".join(str(part) for part in detail["loc"]) or "config"
        lines.append(f"{location}: {detail['msg']}")
    return "; ".join(lines)


def load_config(path: str | Path) -> Config:
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"configuration file not found: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"configuration root must be a mapping in {config_path}")
    missing: list[str] = []
    substituted = _substitute_env(raw, "", missing)
    if missing:
        raise ConfigError(
            "missing required environment variable(s): " + ", ".join(sorted(set(missing)))
        )
    try:
        return Config.model_validate(substituted)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(exc)) from exc


def summarize_config(config: Config) -> dict[str, Any]:
    return {
        "storage": config.storage.backend,
        "server": {"host": config.server.host, "port": config.server.port},
        "keys": [
            {
                "id": key.id,
                "key": "***",
                "rpm": key.rpm,
                "tpm": key.tpm,
                "daily_cost_usd": key.daily_cost_usd,
                "total_cost_usd": key.total_cost_usd,
            }
            for key in config.keys
        ],
        "providers": [
            {"name": provider.name, "base_url": provider.base_url, "api_key": "***"}
            for provider in config.providers
        ],
        "models": sorted(config.models),
    }
