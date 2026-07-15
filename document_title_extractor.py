import os
import json
import base64
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from dotenv import load_dotenv
from litellm import completion


load_dotenv()


INPUT_EXCEL = Path(
    os.getenv(
        "AI_METADATA_EXCEL",
        "files_metadata.xlsx"
    )
)

OUTPUT_EXCEL = Path(
    os.getenv(
        "AI_TITLES_EXCEL",
        "files_metadata_with_titles.xlsx"
    )
)


MAX_WORKERS = 5


DEPLOYMENT_NAME = os.getenv(
    "AZURE_OPENAI_CHAT_DEPLOYMENT"
)

AZURE_API_BASE = (
    os.getenv("AZURE_OPENAI_API_BASE")
    or os.getenv("AZURE_API_BASE", "")
)


# GPT-4o pricing
INPUT_COST_PER_1M = 2.50
OUTPUT_COST_PER_1M = 10.00


SYSTEM_PROMPT = """
You are an expert document analysis assistant for an AI-powered document management and taxonomy system.

Your task is to analyze the first-page preview image of a document and extract:
1. document_title
2. document_summary

The preview image is the primary source of information.

Use the file name, file extension, relative path, email subject, email sender, email date, and document type only as weak supporting context if the image is unclear.

Rules:
- If a clear title is visible, extract it exactly.
- If no clear title is visible, infer a short professional title from the visible content.
- Do not simply repeat the filename unless it genuinely represents the document.
- Write a concise summary in 1 to 3 sentences.
- If the image is unclear or has insufficient information, say that clearly.
- Do not invent information that is not visible or strongly implied.
- Return only valid JSON.
- Do not include markdown or explanations.

Return exactly this JSON structure:
{
  "document_title": "",
  "document_summary": ""
}
"""


def image_to_base64(image_path):
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Preview image was not found: {image_path}"
        )

    with open(
        image_path,
        "rb"
    ) as image_file:
        return base64.b64encode(
            image_file.read()
        ).decode("utf-8")


def clean_json_response(content):
    if not content:
        raise ValueError(
            "The AI returned an empty response."
        )

    content = content.strip()

    if content.startswith("```json"):
        content = (
            content
            .replace("```json", "")
            .replace("```", "")
            .strip()
        )

    elif content.startswith("```"):
        content = (
            content
            .replace("```", "")
            .strip()
        )

    return json.loads(content)


def get_usage(response):
    usage = getattr(
        response,
        "usage",
        None
    )

    if not usage:
        return 0, 0, 0

    return (
        getattr(
            usage,
            "prompt_tokens",
            0
        ) or 0,
        getattr(
            usage,
            "completion_tokens",
            0
        ) or 0,
        getattr(
            usage,
            "total_tokens",
            0
        ) or 0
    )


def calculate_cost(
    prompt_tokens,
    completion_tokens
):
    input_cost = (
        prompt_tokens / 1_000_000
    ) * INPUT_COST_PER_1M

    output_cost = (
        completion_tokens / 1_000_000
    ) * OUTPUT_COST_PER_1M

    return input_cost + output_cost


def analyze_document(
    index,
    row
):
    preview_path = str(
        row.get(
            "Preview Image Path",
            ""
        )
    ).strip()

    preview_status = str(
        row.get(
            "Preview Status",
            ""
        )
    ).strip()

    if (
        preview_status != "Success"
        or not preview_path
    ):
        return (
            index,
            "",
            "No preview image available.",
            0,
            0,
            0,
            0.0,
            False
        )

    try:
        image_base64 = image_to_base64(
            preview_path
        )

        user_prompt = f"""
Analyze the attached first-page preview image.

File Name:
{row.get("File Name", "")}

File Extension:
{row.get("File Extension", "")}

Relative Path:
{row.get("Relative Path", "")}

Document Type:
{row.get("Document Type", "")}

Email Subject:
{row.get("Email Subject", "")}

Email Sender:
{row.get("Email Sender", "")}

Email Date:
{row.get("Email Date", "")}

Use the preview image as the main source.
Use file name, relative path, email metadata, and document type only as weak supporting context.

Return only valid JSON.
"""

        completion_arguments = {
            "model": f"azure/{DEPLOYMENT_NAME}",
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": user_prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": (
                                    "data:image/png;base64,"
                                    f"{image_base64}"
                                )
                            }
                        }
                    ]
                }
            ],
            "temperature": 0
        }

        if AZURE_API_BASE:
            completion_arguments["api_base"] = (
                AZURE_API_BASE
            )

        response = completion(
            **completion_arguments
        )

        content = (
            response
            .choices[0]
            .message
            .content
        )

        data = clean_json_response(
            content
        )

        (
            prompt_tokens,
            completion_tokens,
            total_tokens
        ) = get_usage(response)

        cost = calculate_cost(
            prompt_tokens,
            completion_tokens
        )

        title = data.get(
            "document_title",
            ""
        )

        summary = data.get(
            "document_summary",
            ""
        )

        return (
            index,
            title,
            summary,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            cost,
            True
        )

    except Exception as error:
        error_text = str(error)

        if (
            "ContentPolicyViolation" in error_text
            or "content management policy"
            in error_text.lower()
            or "content filter"
            in error_text.lower()
        ):
            return (
                index,
                "",
                (
                    "AI skipped: Azure content "
                    "policy filter triggered."
                ),
                0,
                0,
                0,
                0.0,
                False
            )

        return (
            index,
            "",
            f"AI failed: {error}",
            0,
            0,
            0,
            0.0,
            False
        )


print("=" * 60)
print("DOCUMENT TITLE AND SUMMARY EXTRACTION")
print("=" * 60)


if not DEPLOYMENT_NAME:
    raise Exception(
        "AZURE_OPENAI_CHAT_DEPLOYMENT "
        "is missing in .env file."
    )


if not INPUT_EXCEL.exists():
    raise FileNotFoundError(
        f"Metadata Excel file was not found: "
        f"{INPUT_EXCEL}"
    )


OUTPUT_EXCEL.parent.mkdir(
    parents=True,
    exist_ok=True
)


df = pd.read_excel(
    INPUT_EXCEL
)


for col in [
    "AI Document Title",
    "AI Document Summary",
    "Title Prompt Tokens",
    "Title Completion Tokens",
    "Title Total Tokens",
    "Title Cost (USD)"
]:
    if col not in df.columns:
        if "Cost" in col:
            df[col] = 0.0

        elif "Tokens" in col:
            df[col] = 0

        else:
            df[col] = ""


tasks = []


for index, row in df.iterrows():
    if (
        str(
            row.get(
                "Preview Status",
                ""
            )
        ).strip()
        != "Success"
    ):
        df.at[
            index,
            "AI Document Summary"
        ] = "No preview image available."

        continue

    existing_title = str(
        row.get(
            "AI Document Title",
            ""
        )
    ).strip()

    existing_summary = str(
        row.get(
            "AI Document Summary",
            ""
        )
    ).strip()

    if existing_title and existing_summary:
        continue

    tasks.append(
        (
            index,
            row.copy()
        )
    )


total_tasks = len(tasks)
completed = 0
success = 0
failed = 0

total_prompt_tokens = 0
total_completion_tokens = 0
total_tokens = 0
total_cost = 0.0


with ThreadPoolExecutor(
    max_workers=MAX_WORKERS
) as executor:

    futures = [
        executor.submit(
            analyze_document,
            index,
            row
        )
        for index, row in tasks
    ]

    for future in as_completed(futures):
        (
            index,
            title,
            summary,
            prompt_tokens,
            completion_tokens,
            row_total_tokens,
            cost,
            ok
        ) = future.result()

        df.at[
            index,
            "AI Document Title"
        ] = title

        df.at[
            index,
            "AI Document Summary"
        ] = summary

        df.at[
            index,
            "Title Prompt Tokens"
        ] = prompt_tokens

        df.at[
            index,
            "Title Completion Tokens"
        ] = completion_tokens

        df.at[
            index,
            "Title Total Tokens"
        ] = row_total_tokens

        df.at[
            index,
            "Title Cost (USD)"
        ] = round(
            cost,
            8
        )

        total_prompt_tokens += prompt_tokens
        total_completion_tokens += completion_tokens
        total_tokens += row_total_tokens
        total_cost += cost

        completed += 1

        if ok:
            success += 1
        else:
            failed += 1

        if completed % 50 == 0:
            df.to_excel(
                OUTPUT_EXCEL,
                index=False
            )

            print(
                f"Processed "
                f"{completed}/{total_tasks}"
            )


df.to_excel(
    OUTPUT_EXCEL,
    index=False
)


print(f"Total Rows              : {len(df)}")
print(f"AI Tasks Processed      : {total_tasks}")
print(f"AI Success              : {success}")
print(f"AI Failed               : {failed}")
print(f"Title Prompt Tokens     : {total_prompt_tokens}")
print(
    f"Title Completion Tokens : "
    f"{total_completion_tokens}"
)
print(f"Title Total Tokens      : {total_tokens}")
print(f"Estimated Cost USD      : ${total_cost:.6f}")
print(f"Output Excel            : {OUTPUT_EXCEL}")
print("=" * 60)