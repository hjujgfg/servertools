from fastapi import FastAPI
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse

_DARK_SWAGGER_CSS = """
<style>
  body { background: #121212; margin: 0; }
  .swagger-ui { filter: invert(88%) hue-rotate(180deg); }
  .swagger-ui .microlight { filter: invert(100%) hue-rotate(180deg); }
</style>
"""


def register_dark_docs(app: FastAPI) -> None:
    @app.get("/docs", include_in_schema=False)
    async def swagger_ui_dark() -> HTMLResponse:
        response = get_swagger_ui_html(
            openapi_url=app.openapi_url or "/openapi.json",
            title=f"{app.title} - Docs",
        )
        html = response.body.decode("utf-8").replace("</head>", f"{_DARK_SWAGGER_CSS}</head>")
        return HTMLResponse(content=html)
