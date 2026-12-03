"""FastAPI 应用工厂与生命周期管理。"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .api.deps import build_container
from .api.v1.router import api_router
from .core.config import Settings
from .core.logging import setup_logging


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    cfg = settings or Settings()
    logger = setup_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("SegLabel %s 启动 | weights=%s | workspace=%s", __version__, cfg.weights_dir, cfg.workspace_dir)
        app.state.container.start_cleanup_loop()
        yield
        logger.info("SegLabel 服务正在关闭，刷新全部用户工作区元数据...")
        app.state.container.stop_cleanup_loop()
        app.state.container.flush_all()

    app = FastAPI(
        title="SegLabel · BiRefNet 高精度实例分割服务",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.container = build_container(cfg)
    app.include_router(api_router, prefix="/api/v1")

    web_dir = Path(__file__).resolve().parent / "web"
    app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(str(web_dir / "index.html"))

    return app


# 支持 `uvicorn seglabel.main:app` 直接启动
app = create_app()
