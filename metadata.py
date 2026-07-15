import os
import re
import cv2
import fitz
import hashlib
import mimetypes
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import extract_msg
from PIL import Image, ImageDraw


fitz.TOOLS.mupdf_display_errors(False)
fitz.TOOLS.mupdf_display_warnings(False)


DATA_FOLDER = Path(
    os.getenv(
        "AI_DATA_FOLDER",
        "data"
    )
)

PREVIEW_FOLDER = Path(
    os.getenv(
        "AI_PREVIEW_FOLDER",
        "first_page_previews"
    )
)

OUTPUT_EXCEL = Path(
    os.getenv(
        "AI_METADATA_EXCEL",
        "files_metadata.xlsx"
    )
)


PREVIEW_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_EXCEL.parent.mkdir(
    parents=True,
    exist_ok=True
)


def get_mime_type(file_path):
    mime, _ = mimetypes.guess_type(
        str(file_path)
    )

    return mime or "Unknown"


def safe_name(file_path):
    relative = str(
        file_path.relative_to(DATA_FOLDER)
    )

    safe = re.sub(
        r'[<>:"/\\|?*]',
        "_",
        relative
    )

    safe = safe.replace(
        " ",
        "_"
    )

    file_hash = hashlib.md5(
        relative.encode()
    ).hexdigest()[:8]

    safe = (
        Path(safe)
        .with_suffix("")
        .as_posix()
        .replace("/", "_")
    )

    return f"{safe}_{file_hash}"


def pdf_preview(
    pdf_path,
    output_image
):
    doc = fitz.open(pdf_path)

    try:
        if len(doc) == 0:
            raise Exception(
                "PDF contains no pages"
            )

        page = doc.load_page(0)

        pix = page.get_pixmap(
            dpi=100
        )

        pix.save(
            str(output_image)
        )

    finally:
        doc.close()


def image_preview(
    image_path,
    output_image
):
    with Image.open(image_path) as img:
        img.thumbnail(
            (1000, 1000)
        )

        img.convert("RGB").save(
            output_image
        )


def video_preview(
    video_path,
    output_image
):
    cap = cv2.VideoCapture(
        str(video_path)
    )

    success, frame = cap.read()

    cap.release()

    if not success:
        raise Exception(
            "Unable to capture first video frame"
        )

    cv2.imwrite(
        str(output_image),
        frame
    )


def msg_preview(
    msg_path,
    output_image
):
    msg = extract_msg.Message(
        str(msg_path)
    )

    try:
        subject = (
            msg.subject
            or "No Subject"
        )

        sender = (
            msg.sender
            or "Unknown Sender"
        )

        date = (
            str(msg.date)
            if msg.date
            else "Unknown Date"
        )

        text = (
            f"Subject: {subject}\n"
            f"Sender: {sender}\n"
            f"Date: {date}"
        )

        img = Image.new(
            "RGB",
            (1200, 500),
            "white"
        )

        draw = ImageDraw.Draw(img)

        y = 40

        for line in text.splitlines():
            draw.text(
                (40, y),
                line[:120],
                fill="black"
            )

            y += 40

        img.save(output_image)

        return (
            subject,
            sender,
            date
        )

    finally:
        try:
            msg.close()
        except Exception:
            pass


def convert_to_pdf(
    file_path,
    temp_folder
):
    libreoffice_path = Path(
        r"C:\Program Files\LibreOffice\program\soffice.exe"
    )

    if not libreoffice_path.exists():
        raise FileNotFoundError(
            "LibreOffice was not found at: "
            f"{libreoffice_path}"
        )

    subprocess.run(
        [
            str(libreoffice_path),
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(temp_folder),
            str(file_path)
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True
    )

    return (
        Path(temp_folder)
        / f"{file_path.stem}.pdf"
    )


def generate_preview(file_path):
    preview_path = (
        PREVIEW_FOLDER
        / f"{safe_name(file_path)}_preview.png"
    )

    mime = get_mime_type(
        file_path
    )

    ext = file_path.suffix.lower()

    email_subject = ""
    email_sender = ""
    email_date = ""

    try:
        if ext == ".msg":
            (
                email_subject,
                email_sender,
                email_date
            ) = msg_preview(
                file_path,
                preview_path
            )

            return (
                "Success",
                str(preview_path),
                "",
                email_subject,
                email_sender,
                email_date
            )

        if mime == "application/pdf":
            pdf_preview(
                file_path,
                preview_path
            )

            return (
                "Success",
                str(preview_path),
                "",
                "",
                "",
                ""
            )

        elif mime.startswith("image/"):
            image_preview(
                file_path,
                preview_path
            )

            return (
                "Success",
                str(preview_path),
                "",
                "",
                "",
                ""
            )

        elif mime.startswith("video/"):
            video_preview(
                file_path,
                preview_path
            )

            return (
                "Success",
                str(preview_path),
                "",
                "",
                "",
                ""
            )

        else:
            with tempfile.TemporaryDirectory() as temp_dir:
                pdf_path = convert_to_pdf(
                    file_path,
                    temp_dir
                )

                if pdf_path.exists():
                    pdf_preview(
                        pdf_path,
                        preview_path
                    )

                    return (
                        "Success",
                        str(preview_path),
                        "",
                        "",
                        "",
                        ""
                    )

                return (
                    "Failed",
                    "",
                    "LibreOffice could not convert this file",
                    "",
                    "",
                    ""
                )

    except Exception as error:
        return (
            "Failed",
            "",
            str(error),
            "",
            "",
            ""
        )


print("=" * 60)
print("AI DOCUMENT METADATA GENERATOR")
print("=" * 60)
print(f"Scanning folder : {DATA_FOLDER.resolve()}")
print(f"Preview folder  : {PREVIEW_FOLDER.resolve()}")
print("Processing files...\n")


if not DATA_FOLDER.exists():
    raise FileNotFoundError(
        f"Data folder was not found: {DATA_FOLDER}"
    )


records = []

total_files = 0
success = 0
failed = 0


for file_path in DATA_FOLDER.rglob("*"):
    if not file_path.is_file():
        continue

    total_files += 1

    (
        status,
        preview_path,
        error,
        email_subject,
        email_sender,
        email_date
    ) = generate_preview(file_path)

    if status == "Success":
        success += 1
    else:
        failed += 1

    records.append({
        "Relative Path": str(
            file_path.relative_to(DATA_FOLDER)
        ),
        "File Name": file_path.name,
        "File Extension": file_path.suffix.lower(),
        "Preview Image Path": preview_path,
        "Preview Status": status,
        "Email Subject": email_subject,
        "Email Sender": email_sender,
        "Email Date": email_date,
        "Error / Notes": error
    })


df = pd.DataFrame(records)

df.to_excel(
    OUTPUT_EXCEL,
    index=False
)


print("=" * 60)
print("PROCESSING COMPLETE")
print("=" * 60)
print(f"Total Files Processed : {total_files}")
print(f"Preview Generated     : {success}")
print(f"Failed Files          : {failed}")
print(f"Excel File            : {OUTPUT_EXCEL}")
print(f"Preview Path          : {PREVIEW_FOLDER.resolve()}")
print("=" * 60)