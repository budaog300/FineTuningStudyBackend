import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from uvicorn import lifespan

from .models import Query, SelectModel
from inference.qwen_generate import Inference


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.inference = Inference()
    app.state.loaded = False
    app.state.model = None
    app.state.modelPath = None
    yield

app = FastAPI(lifespan=lifespan)

origins = ['*']
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def health():
    return {"status": "ok"}


@app.get("/models")
async def models():
    try:
        paths = "./fine_tuning/models"
        directory = os.listdir(paths)
        models = [{"id": i, "modelPath": os.path.join(paths, d).replace("\\", "/"), "name": d} for i, d in enumerate(directory)]
        models.append({"id": len(models), "modelPath": "Qwen/Qwen2.5-3B-Instruct", "name": "Qwen/Qwen2.5-3B-Instruct"})
        models.append({"id": len(models) + 1, "modelPath": "Qwen/Qwen2.5-14B-Instruct", "name": "Qwen/Qwen2.5-14B-Instruct"})
        return {"models": models}
    except Exception as e:
        print(e)
        return {"status": f'{str(e)}'}


@app.get("/model_state")
async def model_state():
    try:
        return {
            "status": app.state.loaded,
            "name": app.state.model,
            "modelPath": app.state.modelPath
        }
    except Exception as e:
        print(e)
        return {"status": f'{str(e)}'}


@app.post("/select_model")
async def select_model(request: SelectModel):
    try:
        modelPath = request.modelPath
        print("app.state.modelPath", app.state.modelPath)
        print("modelPath", modelPath)

        if app.state.loaded and app.state.modelPath == modelPath:
            return {
                "status": "loaded",
                "modelPath": app.state.modelPath,
                "name": app.state.model
            }

        if app.state.loaded and app.state.modelPath != modelPath:
            await app.state.inference.unload()

        loaded = await app.state.inference.load(modelPath)
        if loaded:
            app.state.loaded = True
            app.state.model = os.path.basename(modelPath)
            app.state.modelPath = modelPath
            return {"status": "loaded", "modelPath": modelPath, "name": app.state.model}

        app.state.loaded = False
        return {"status": "failed", "modelPath": modelPath}
    except Exception as e:
        print(e)
        return {"status": f'{str(e)}'}


@app.post("/generate")
async def generate(request: Query):
    try:
        if app.state.inference.model is None or app.state.inference.tokenizer is None:
            raise HTTPException(status_code=400, detail="Модель либо токенайзер не загружены. Сначала выберите модель!!!")
        query = request.query
        if query:
            response = app.state.inference.generate(query)
            print(f'{response["execution_time"]/60:.2f} мин')
            return {
                "filename": response["filename"],
                "article": response["article"],
                "time": response["execution_time"],
            }
    except Exception as e:
        print(e)
        return {"status": f'{str(e)}'}


@app.get("/download/{filename}")
async def download(filename: str):
    file_path = f"./inference/articles/{filename}"
    if not os.path.exists(file_path):
        print("Ищу файл:", file_path)
        raise HTTPException(status_code=404, detail="Файл не найден")
    return FileResponse(
        file_path,
        filename="Статья.md",
        media_type="multipart/form-data"
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)