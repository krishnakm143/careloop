"""Static web UI: clinician console (`/console`) and patient chat (`/chat/{patient_id}`).

Plain HTML, CSS and ES-module JavaScript: no build step and no third-party scripts. The only external
resource is the optional Google Fonts stylesheet, and every page renders correctly without it.
`mount_ui(app)` adds the routes; the pages call the same REST + SSE API as any other client, so
authorisation is enforced server-side by the bearer-token roles, never by the UI.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from starlette.staticfiles import StaticFiles

from careloop.memory.store import IsolationError, validate_patient_id

UI_DIR = Path(__file__).resolve().parent
STATIC_DIR = UI_DIR / "static"

# Scripts and connections are same-origin only. Google Fonts is the one optional external host.
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' https://fonts.googleapis.com; "
    "font-src https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
PAGE_HEADERS = {
    "Content-Security-Policy": CSP,
    "Cache-Control": "no-cache",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
}


class _UIStatic(StaticFiles):
    """Static files revalidated on every load (ETag), so a deploy never serves a stale console."""

    def file_response(self, *args, **kwargs):  # type: ignore[override]
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response


def _page(name: str) -> FileResponse:
    return FileResponse(UI_DIR / name, media_type="text/html; charset=utf-8", headers=PAGE_HEADERS)


def mount_ui(app: FastAPI) -> None:
    """Serve `/console`, `/chat/{patient_id}` and `/static/ui/*`. Pages are public; the API they call is not."""

    @app.get("/", include_in_schema=False)
    async def _root() -> RedirectResponse:
        return RedirectResponse("/console", status_code=307)

    @app.get("/console", include_in_schema=False)
    async def _console() -> FileResponse:
        return _page("console.html")

    @app.get("/chat/{patient_id}", include_in_schema=False)
    async def _chat(patient_id: str) -> FileResponse:
        try:
            validate_patient_id(patient_id)
        except IsolationError as exc:
            raise HTTPException(404, "unknown patient") from exc
        return _page("chat.html")

    app.mount("/static/ui", _UIStatic(directory=STATIC_DIR), name="ui-static")
