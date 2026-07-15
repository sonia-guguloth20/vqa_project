import gradio as gr
import requests

API_URL = "http://127.0.0.1:8000/predict"

def ask_question(image_path, question):

    if image_path is None:
        return "Please upload an image."

    if question.strip() == "":
        return "Please enter a question."

    with open(image_path, "rb") as img:

        response = requests.post(
            API_URL,
            files={
                "image": img
            },
            data={
                "question": question
            }
        )

    if response.status_code == 200:
        return response.json()["answer"]

    return "Error: Backend not responding."


demo = gr.Interface(
    fn=ask_question,

    inputs=[
        gr.Image(type="filepath", label="Upload Image"),
        gr.Textbox(label="Ask your Question")
    ],

    outputs=gr.Textbox(label="Answer"),

    title="Visual Question Answering",

    description="Upload an image and ask any question about it."
)

demo.launch()