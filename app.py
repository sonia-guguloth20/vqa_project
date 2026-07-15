from fastapi import FastAPI, UploadFile, File, Form
from PIL import Image
from io import BytesIO
from model import predict_answer

app = FastAPI()


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    question: str = Form(...)
):

    contents = await image.read()

    img = Image.open(
        BytesIO(contents)
    ).convert("RGB")

    answer = predict_answer(
        img,
        question
    )

    return {
        "answer": answer
    }