from fastapi import FastAPI
from backend.routes import upload, index, ask, health

app = FastAPI(title="Enterprise Knowledge Assistant API")

app.include_router(upload.router)
app.include_router(index.router)
app.include_router(ask.router)
app.include_router(health.router)

@app.get("/")
async def root():
    return {"message": "Enterprise Knowledge Assistant API"}