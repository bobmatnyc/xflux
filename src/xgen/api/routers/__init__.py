"""Per-domain FastAPI routers for the xgen REST API.

Why: create_app() was a ~1150-line god-function defining every route inline.
     Splitting the routes into per-domain APIRouters keeps each domain's handlers
     together and lets create_app() become a slim composition root that only
     builds app.state, includes the routers, and mounts the Lightbox SPA.
What: Each submodule exposes a module-level `router: APIRouter` that create_app()
     include_router()s. The URL paths, methods, request/response models, status
     codes and error shapes are byte-identical to the pre-split inline routes.
Test: The full existing API suite passes unchanged; a route-table snapshot
     confirms paths+methods+names are identical to pre-refactor main.
"""

from __future__ import annotations

from xgen.api.routers.cloud_video import router as cloud_video_router
from xgen.api.routers.develop import router as develop_router
from xgen.api.routers.generate import router as generate_router
from xgen.api.routers.infographic import router as infographic_router
from xgen.api.routers.jobs import router as jobs_router
from xgen.api.routers.output import router as output_router
from xgen.api.routers.providers import router as providers_router
from xgen.api.routers.settings import router as settings_router
from xgen.api.routers.style import router as style_router
from xgen.api.routers.system import router as system_router
from xgen.api.routers.video import router as video_router

#: All routers, in the registration order create_app() uses (which matches the
#: original inline route-definition order so /v1/* still precedes the Lightbox
#: mount and the route table is identical).
ALL_ROUTERS = [
    generate_router,
    infographic_router,
    develop_router,
    style_router,
    video_router,
    cloud_video_router,
    jobs_router,
    providers_router,
    system_router,
    settings_router,
    # Appended: a new route only has to precede the Lightbox mount, and appending
    # leaves every pre-existing route's registration order untouched.
    output_router,
]

__all__ = ["ALL_ROUTERS"]
