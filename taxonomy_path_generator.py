import os
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from dotenv import load_dotenv
from litellm import completion


load_dotenv()


INPUT_EXCEL = Path(
    os.getenv(
        "AI_TITLES_EXCEL",
        "files_metadata_with_titles.xlsx"
    )
)

TAXONOMY_EXCEL = Path(
    os.getenv(
        "AI_TAXONOMY_EXCEL",
        "meta_data.xlsx"
    )
)

OUTPUT_EXCEL = Path(
    os.getenv(
        "AI_TAXONOMY_PATHS_EXCEL",
        "files_metadata_with_taxonomy_paths.xlsx"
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
You are an expert document taxonomy and records classification assistant for a real estate company.

Your task is to generate two paths:

1. free_form_output_path
- AI can freely decide Department, Category, and Document Type.
- It does not need to follow approved taxonomy.
- It must follow:
  Department / Category / Document Type / File Name

2. approved_taxonomy_output_path
- Must strictly follow the approved Department / Category / Document Type taxonomy.
- Do not invent approved Department, approved Category, or approved Document Type.
- It must follow:
  Department / Category / Document Type / File Name

Important rules:
- Use AI Document Title, AI Document Summary, and Document Type as the strongest signals.
- Use File Name as a strong supporting signal.
- Use Relative Path only as a weak supporting signal because the current location may be incorrect.
- For the approved taxonomy, choose only Department, Category, and Document Type from the approved taxonomy list.
- For the free-form taxonomy, you may infer the most appropriate Department, Category, and Document Type.
- Document Type must appear as the third folder level in the output path.
- approved_taxonomy_output_path must use the exact approved Department, Category, and Document Type names from the Approved Taxonomy List.
- Both paths must follow: Department / Category / Document Type / original File Name.
- Confidence must be between 0.0 and 1.0.

Return only valid JSON.
Do not include markdown or explanations.

Return exactly this JSON:

{
  "free_form_output_path": "",
  "free_form_department": "",
  "free_form_category": "",
  "free_form_document_type": "",
  "free_form_confidence": 0.0,
  "approved_taxonomy_output_path": "",
  "approved_department": "",
  "approved_category": "",
  "approved_document_type": "",
  "approved_taxonomy_confidence": 0.0,
  "reason": ""
}
"""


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


def load_taxonomy():
    taxonomy_df = pd.read_excel(
        TAXONOMY_EXCEL
    )

    taxonomy_df.columns = (
        taxonomy_df
        .columns
        .str
        .strip()
    )

    required_columns = [
        "Department",
        "Category",
        "Document Type"
    ]

    for col in required_columns:
        if col not in taxonomy_df.columns:
            raise Exception(
                "Missing required column in taxonomy file: "
                f"{col}"
            )

    taxonomy_df = taxonomy_df.dropna(
        subset=required_columns
    )

    taxonomy_list = []

    for _, row in taxonomy_df.iterrows():
        department = str(
            row["Department"]
        ).strip()

        category = str(
            row["Category"]
        ).strip()

        document_type = str(
            row["Document Type"]
        ).strip()

        if (
            department
            and category
            and document_type
        ):
            taxonomy_list.append(
                f"{department} / "
                f"{category} / "
                f"{document_type}"
            )

    taxonomy_list = sorted(
        set(taxonomy_list)
    )

    if not taxonomy_list:
        raise Exception(
            "No valid Department / Category / "
            "Document Type records found in taxonomy file."
        )

    return "\n".join(
        taxonomy_list
    )


def classify_document(
    index,
    row,
    taxonomy_text
):
    try:
        document_type = (
            row.get(
                "Document Type",
                ""
            )
            or row.get(
                "AI Document Type",
                ""
            )
            or row.get(
                "Free Form Document Type",
                ""
            )
        )

        user_prompt = f"""
Classify this document and generate both free-form and approved taxonomy paths.

Document Metadata:

Relative Path:
{row.get("Relative Path", "")}

File Name:
{row.get("File Name", "")}

File Extension:
{row.get("File Extension", "")}

AI Document Title:
{row.get("AI Document Title", "")}

AI Document Summary:
{row.get("AI Document Summary", "")}

Document Type:
{document_type}

Approved Department / Category / Document Type Taxonomy:
{taxonomy_text}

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
                    "content": user_prompt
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

        prompt_tokens, completion_tokens, total_tokens = (
            get_usage(response)
        )

        cost = calculate_cost(
            prompt_tokens,
            completion_tokens
        )

        return (
            index,
            data,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            cost,
            True
        )

    except Exception as error:
        return (
            index,
            {
                "reason": f"AI failed: {error}"
            },
            0,
            0,
            0,
            0.0,
            False
        )


print("=" * 60)
print("TAXONOMY PATH GENERATION")
print("=" * 60)


if not DEPLOYMENT_NAME:
    raise Exception(
        "AZURE_OPENAI_CHAT_DEPLOYMENT "
        "is missing in .env file."
    )


if not INPUT_EXCEL.exists():
    raise FileNotFoundError(
        f"Title Excel file was not found: {INPUT_EXCEL}"
    )


if not TAXONOMY_EXCEL.exists():
    raise FileNotFoundError(
        f"Taxonomy Excel file was not found: {TAXONOMY_EXCEL}"
    )


OUTPUT_EXCEL.parent.mkdir(
    parents=True,
    exist_ok=True
)


df = pd.read_excel(
    INPUT_EXCEL
)

taxonomy_text = load_taxonomy()


new_columns = [
    "Free Form Output Path",
    "Free Form Department",
    "Free Form Category",
    "Free Form Document Type",
    "Free Form Confidence",
    "Approved Taxonomy Output Path",
    "Approved Department",
    "Approved Category",
    "Approved Document Type",
    "Approved Taxonomy Confidence",
    "Taxonomy Reason",
    "Taxonomy Prompt Tokens",
    "Taxonomy Completion Tokens",
    "Taxonomy Total Tokens",
    "Taxonomy Cost (USD)"
]


for col in new_columns:
    if col not in df.columns:
        if "Confidence" in col:
            df[col] = pd.Series(
                dtype="float64"
            )

        elif "Cost" in col:
            df[col] = 0.0

        elif "Tokens" in col:
            df[col] = 0

        else:
            df[col] = ""


tasks = []


for index, row in df.iterrows():
    if str(
        row.get(
            "Approved Taxonomy Output Path",
            ""
        )
    ).strip():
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
            classify_document,
            index,
            row,
            taxonomy_text
        )
        for index, row in tasks
    ]

    for future in as_completed(futures):
        (
            index,
            result,
            prompt_tokens,
            completion_tokens,
            row_total_tokens,
            cost,
            ok
        ) = future.result()

        if ok:
            df.at[
                index,
                "Free Form Output Path"
            ] = result.get(
                "free_form_output_path",
                ""
            )

            df.at[
                index,
                "Free Form Department"
            ] = result.get(
                "free_form_department",
                ""
            )

            df.at[
                index,
                "Free Form Category"
            ] = result.get(
                "free_form_category",
                ""
            )

            df.at[
                index,
                "Free Form Document Type"
            ] = result.get(
                "free_form_document_type",
                ""
            )

            df.at[
                index,
                "Free Form Confidence"
            ] = float(
                result.get(
                    "free_form_confidence",
                    0
                ) or 0
            )

            df.at[
                index,
                "Approved Taxonomy Output Path"
            ] = result.get(
                "approved_taxonomy_output_path",
                ""
            )

            df.at[
                index,
                "Approved Department"
            ] = result.get(
                "approved_department",
                ""
            )

            df.at[
                index,
                "Approved Category"
            ] = result.get(
                "approved_category",
                ""
            )

            df.at[
                index,
                "Approved Document Type"
            ] = result.get(
                "approved_document_type",
                ""
            )

            df.at[
                index,
                "Approved Taxonomy Confidence"
            ] = float(
                result.get(
                    "approved_taxonomy_confidence",
                    0
                ) or 0
            )

            df.at[
                index,
                "Taxonomy Reason"
            ] = result.get(
                "reason",
                ""
            )

            success += 1

        else:
            df.at[
                index,
                "Taxonomy Reason"
            ] = result.get(
                "reason",
                "AI failed"
            )

            failed += 1

        df.at[
            index,
            "Taxonomy Prompt Tokens"
        ] = prompt_tokens

        df.at[
            index,
            "Taxonomy Completion Tokens"
        ] = completion_tokens

        df.at[
            index,
            "Taxonomy Total Tokens"
        ] = row_total_tokens

        df.at[
            index,
            "Taxonomy Cost (USD)"
        ] = round(
            cost,
            8
        )

        total_prompt_tokens += prompt_tokens
        total_completion_tokens += completion_tokens
        total_tokens += row_total_tokens
        total_cost += cost

        completed += 1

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


print("=" * 60)
print(f"Total Rows                 : {len(df)}")
print(f"AI Tasks Processed         : {total_tasks}")
print(f"Success                    : {success}")
print(f"Failed                     : {failed}")
print(f"Taxonomy Prompt Tokens     : {total_prompt_tokens}")
print(
    f"Taxonomy Completion Tokens : "
    f"{total_completion_tokens}"
)
print(f"Taxonomy Total Tokens      : {total_tokens}")
print(f"Estimated Cost USD         : ${total_cost:.6f}")
print(f"Output Excel               : {OUTPUT_EXCEL}")
print("=" * 60)