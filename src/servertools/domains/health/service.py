from dataclasses import dataclass


@dataclass(frozen=True)
class HealthSnapshot:
    status: str
    app: str
    env: str


class HealthService:
    """Pure business logic for service health checks (no FastAPI imports)."""

    def __init__(self, app_name: str, app_env: str) -> None:
        self._app_name = app_name
        self._app_env = app_env

    def check(self) -> HealthSnapshot:
        return HealthSnapshot(
            status="okkk",
            app=self._app_name,
            env=self._app_env,
        )
