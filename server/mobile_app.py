"""Local Track 2 same-origin web entry point; does not change server.main."""
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from server.main import app

app.mount('/mobile', StaticFiles(directory=Path(__file__).resolve().parents[1] / 'mobile_web', html=True), name='mobile_web')
