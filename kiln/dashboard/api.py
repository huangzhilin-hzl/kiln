"""Read-only FastAPI router and standalone app for the Kiln Observatory dashboard."""
from __future__ import annotations

from hmac import compare_digest
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from kiln.server.auth import auth_headers

from .loader import (
    BaseDashboardProvider,
    CompositeDashboardProvider,
    LiveJobManagerProvider,
    OfflineRunsProvider,
    RemoteKilnServerProvider,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_dashboard_router(provider: BaseDashboardProvider) -> APIRouter:
    """Create strictly read-only GET endpoints for the Kiln dashboard."""
    router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])

    @router.get("/runs")
    def list_runs():
        return {"runs": provider.list_runs()}

    @router.get("/runs/{run_id}")
    def get_run(run_id: str):
        data = provider.get_run(run_id)
        if data is None:
            raise HTTPException(404, f"unknown run {run_id!r}")
        return data

    @router.get("/runs/{run_id}/board")
    def get_board(
        run_id: str,
        limit: Annotated[int, Query(ge=1, le=2000)] = 400,
        agent: str | None = None,
        q: str | None = None,
    ):
        data = provider.get_board(run_id, limit=limit, agent=agent, q=q)
        if data is None:
            raise HTTPException(404, f"unknown run {run_id!r}")
        return data

    @router.get("/runs/{run_id}/jobs/{job_id}")
    def get_job_detail(run_id: str, job_id: str):
        data = provider.get_job_detail(run_id, job_id)
        if data is None:
            raise HTTPException(404, f"unknown run {run_id!r} or job {job_id!r}")
        return data

    @router.get("/runs/{run_id}/jobs/{job_id}/diff")
    def get_job_diff(
        run_id: str,
        job_id: str,
        base_id: str | None = None,
        full: bool = False,
    ):
        data = provider.get_job_diff(run_id, job_id, base_id=base_id, full=full)
        if data is None:
            raise HTTPException(404, f"unknown run {run_id!r} or job {job_id!r}")
        return data

    return router


def mount_dashboard(
    app: FastAPI,
    *,
    mgr: object,
    board: object,
    micro: object,
    run: object,
    include_offline_siblings: bool = True,
) -> None:
    """Mount read-only dashboard API (inheriting app auth) and static `/ui` shell onto `kiln serve`."""
    live = LiveJobManagerProvider(mgr, board, micro, run)
    offline = (
        OfflineRunsProvider(
            runs_dir=getattr(run, "workdir", "runs"),
            configs_dir="configs",
            profiles_dir="profiles",
            candidates_dir="candidates",
        )
        if include_offline_siblings
        else None
    )
    provider: BaseDashboardProvider = CompositeDashboardProvider(live=live, offline=offline)
    app.include_router(create_dashboard_router(provider))
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/ui", StaticFiles(directory=str(STATIC_DIR), html=True), name="kiln_dashboard_ui")


def create_dashboard_app(
    *,
    runs_dir: str | Path = "runs",
    configs_dir: str | Path | None = "configs",
    profiles_dir: str | Path | None = "profiles",
    candidates_dir: str | Path | None = "candidates",
    server_url: str | None = None,
) -> FastAPI:
    """Create a standalone read-only FastAPI app serving the Kiln Observatory."""
    expected_auth = auth_headers().get("Authorization")

    def authenticate(authorization: Annotated[str | None, Header()] = None):
        if expected_auth and not compare_digest((authorization or "").encode(), expected_auth.encode()):
            raise HTTPException(
                401,
                "A valid bearer token is required",
                headers={"WWW-Authenticate": "Bearer"},
            )

    offline = OfflineRunsProvider(
        runs_dir=runs_dir,
        configs_dir=configs_dir,
        profiles_dir=profiles_dir,
        candidates_dir=candidates_dir,
    )
    remote = RemoteKilnServerProvider(server_url, headers=auth_headers()) if server_url else None
    provider = CompositeDashboardProvider(live=remote, offline=offline)

    app = FastAPI(title="kiln observatory")
    app.include_router(create_dashboard_router(provider), dependencies=[Depends(authenticate)])

    @app.get("/", include_in_schema=False)
    def root_redirect():
        return RedirectResponse(url="/ui/", status_code=307)

    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/ui", StaticFiles(directory=str(STATIC_DIR), html=True), name="kiln_dashboard_ui")
    app.state.dashboard_provider = provider
    return app
