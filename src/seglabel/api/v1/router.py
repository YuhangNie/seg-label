"""汇总 API v1 所有业务路由。"""

from fastapi import APIRouter

from .endpoints import health, images, segment, sources, videos

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(sources.router)
api_router.include_router(images.router)
api_router.include_router(segment.router)
api_router.include_router(videos.router)
