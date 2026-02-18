from pathlib import Path
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
import os

from bird_detector import detect_bird

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = Path("static/uploads")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp"}

Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        return redirect(url_for("index"))

    file = request.files["image"]

    filename = file.filename
    if not filename or filename == "":
        return redirect(url_for("index"))

    if allowed_file(filename):
        filename = secure_filename(filename)
        filepath = app.config["UPLOAD_FOLDER"] / filename
        file.save(filepath)

        try:
            class_name, confidence, recommendation = detect_bird(filepath)
            return render_template(
                "result.html",
                image_path=f"uploads/{filename}",
                class_name=class_name,
                confidence=f"{confidence:.2%}",
                recommendation=recommendation,
            )
        except FileNotFoundError as e:
            return render_template("result.html", error=str(e), image_path=None)
        except Exception as e:
            return render_template(
                "result.html",
                error=f"Error al procesar la imagen: {str(e)}",
                image_path=None,
            )

    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)
