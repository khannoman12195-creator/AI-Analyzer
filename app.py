import os
import uuid

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session
)

from werkzeug.utils import secure_filename

from config import UPLOAD_DIR
from vectorstore import ingest_file, list_documents
from rag import ask_question


app = Flask(__name__)

app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "development-only-change-me"
)

ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}


def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


@app.route("/", methods=["GET", "POST"])
def home():

    if request.method == "POST":

        if "document" in request.files:

            file = request.files["document"]

            if file.filename == "":
                flash("Please select a document.")
                return redirect(url_for("home"))

            if not allowed_file(file.filename):
                flash("Only PDF, DOCX and TXT files are allowed.")
                return redirect(url_for("home"))

            filename = secure_filename(file.filename)

            file_path = os.path.join(UPLOAD_DIR, filename)

            file.save(file_path)

            try:
                result = ingest_file(file_path)
                flash(result)

            except Exception as error:
                flash(f"Upload failed: {error}")

            return redirect(url_for("home"))

        question = request.form.get("question", "").strip()

        if question:

            messages = session.get("messages", [])

            messages.append({
                "role": "user",
                "content": question
            })

            try:
                answer = ask_question(question)

            except Exception as error:
                answer = f"Error: {error}"

            messages.append({
                "role": "assistant",
                "content": answer
            })

            session["messages"] = messages

            return redirect(url_for("home"))

    documents = list_documents()

    messages = session.get("messages", [])

    return render_template(
        "index.html",
        documents=documents,
        messages=messages
    )


@app.route("/new-chat")
def new_chat():

    session["messages"] = []
    session["thread_id"] = str(uuid.uuid4())

    return redirect(url_for("home"))


if __name__ == "__main__":
    app.run(debug=True)