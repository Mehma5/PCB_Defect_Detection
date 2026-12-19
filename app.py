
import os
import json
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from PIL import Image

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

model = load_model("pcb_defect_mobilenetv2.keras")

with open("class_names.json", "r") as f:
    class_names = json.load(f)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    image_path = None
    error = None

    if request.method == "POST":
        file = request.files.get("pcb_image")

        if not file or file.filename == "":
            error = "Please select a PCB image."
        else:
            try:
                image = Image.open(file.stream).convert("RGB")
                image = image.resize((224, 224))

                image_path = "static/uploads/" + file.filename
                image.save(image_path)

                img_array = np.array(image, dtype=np.float32)
                img_array = np.expand_dims(img_array, axis=0)

                predictions = model.predict(img_array, verbose=0)
                predicted_index = int(np.argmax(predictions[0]))

                result = class_names[str(predicted_index + 1)]
                confidence = round(
                    float(predictions[0][predicted_index]) * 100, 2
                )

            except Exception:
                error = "Unable to process this image. Please try another."

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        image_path=image_path,
        error=error
    )

if __name__ == "__main__":
    app.run(debug=True)
