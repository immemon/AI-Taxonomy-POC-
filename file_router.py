import os
import re
import shutil
from pathlib import Path

import pandas as pd


DATA_FOLDER = Path(
    os.getenv(
        "AI_DATA_FOLDER",
        "data"
    )
)

INPUT_EXCEL = Path(
    os.getenv(
        "AI_TAXONOMY_PATHS_EXCEL",
        "files_metadata_with_taxonomy_paths.xlsx"
    )
)

FINAL_OUTPUT_FOLDER = Path(
    os.getenv(
        "AI_FINAL_OUTPUT_FOLDER",
        "."
    )
)


FREE_FORM_ROOT = (
    FINAL_OUTPUT_FOLDER
    / "free_form_output"
)

APPROVED_TAXONOMY_ROOT = (
    FINAL_OUTPUT_FOLDER
    / "approved_taxonomy_output"
)

LOW_CONFIDENCE_ROOT = (
    FINAL_OUTPUT_FOLDER
    / "needs_review_low_confidence"
)

FAILED_FILES_ROOT = (
    FINAL_OUTPUT_FOLDER
    / "could_not_open_or_process"
)


OUTPUT_EXCEL = Path(
    os.getenv(
        "AI_ROUTING_EXCEL",
        str(
            FINAL_OUTPUT_FOLDER
            / "files_metadata_with_routing_results.xlsx"
        )
    )
)


CONFIDENCE_THRESHOLD = 0.60


def clean_name(name):
    name = str(name).strip()

    name = re.sub(
        r'[<>:"/\\|?*]',
        "_",
        name
    )

    return name


def safe_copy(
    source_file,
    output_root,
    relative_path
):
    parts = Path(
        relative_path
    ).parts

    parts = [
        clean_name(part)
        for part in parts
    ]

    destination_file = (
        output_root.joinpath(*parts)
    )

    destination_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if destination_file.exists():
        stem = destination_file.stem
        suffix = destination_file.suffix
        counter = 1

        while destination_file.exists():
            destination_file = (
                destination_file.parent
                / f"{stem}_{counter}{suffix}"
            )

            counter += 1

    shutil.copy2(
        source_file,
        destination_file
    )

    return str(destination_file)


def copy_file(
    source_file,
    output_root,
    output_path
):
    parts = (
        str(output_path)
        .replace("\\", "/")
        .split("/")
    )

    parts = [
        clean_name(part)
        for part in parts
        if part.strip()
    ]

    # Expected path:
    # Department / Category / Document Type / File Name
    if len(parts) < 4:
        return False, ""

    file_name = parts[-1]
    folder_parts = parts[:-1]

    destination_folder = (
        output_root.joinpath(
            *folder_parts
        )
    )

    destination_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    destination_file = (
        destination_folder
        / file_name
    )

    if destination_file.exists():
        stem = destination_file.stem
        suffix = destination_file.suffix
        counter = 1

        while destination_file.exists():
            destination_file = (
                destination_folder
                / f"{stem}_{counter}{suffix}"
            )

            counter += 1

    shutil.copy2(
        source_file,
        destination_file
    )

    return (
        True,
        str(destination_file)
    )


if not DATA_FOLDER.exists():
    raise FileNotFoundError(
        f"Data folder was not found: "
        f"{DATA_FOLDER}"
    )


if not INPUT_EXCEL.exists():
    raise FileNotFoundError(
        "Taxonomy paths Excel file was not found: "
        f"{INPUT_EXCEL}"
    )


FINAL_OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_EXCEL.parent.mkdir(
    parents=True,
    exist_ok=True
)


df = pd.read_excel(
    INPUT_EXCEL
)


FREE_FORM_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

APPROVED_TAXONOMY_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

LOW_CONFIDENCE_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

FAILED_FILES_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


for col in [
    "Free Form Routed File",
    "Approved Routed File",
    "Review Status",
    "Review Reason"
]:
    if col not in df.columns:
        df[col] = ""


total = len(df)
low_confidence = 0
failed = 0
routed = 0


for index, row in df.iterrows():
    try:
        relative_path = str(
            row.get(
                "Relative Path",
                ""
            )
        ).strip()

        source_file = (
            DATA_FOLDER
            / relative_path
        )

        if not source_file.exists():
            failed += 1

            df.at[
                index,
                "Review Status"
            ] = "Failed"

            df.at[
                index,
                "Review Reason"
            ] = "Source file not found"

            continue

        preview_status = str(
            row.get(
                "Preview Status",
                ""
            )
        ).strip()

        error_notes = str(
            row.get(
                "Error / Notes",
                ""
            )
        ).strip()

        if preview_status != "Success":
            routed_file = safe_copy(
                source_file,
                FAILED_FILES_ROOT,
                relative_path
            )

            df.at[
                index,
                "Approved Routed File"
            ] = routed_file

            df.at[
                index,
                "Review Status"
            ] = "Could Not Open / Process"

            df.at[
                index,
                "Review Reason"
            ] = (
                error_notes
                if error_notes
                else "Preview was not generated"
            )

            failed += 1
            continue

        confidence = row.get(
            "Approved Taxonomy Confidence",
            0
        )

        try:
            confidence = float(
                confidence
            )

        except (
            TypeError,
            ValueError
        ):
            confidence = 0

        if confidence <= CONFIDENCE_THRESHOLD:
            routed_file = safe_copy(
                source_file,
                LOW_CONFIDENCE_ROOT,
                relative_path
            )

            df.at[
                index,
                "Approved Routed File"
            ] = routed_file

            df.at[
                index,
                "Review Status"
            ] = "Needs Review"

            df.at[
                index,
                "Review Reason"
            ] = (
                "Approved taxonomy confidence "
                "below or equal to "
                f"{CONFIDENCE_THRESHOLD}"
            )

            low_confidence += 1
            continue

        free_path = str(
            row.get(
                "Free Form Output Path",
                ""
            )
        ).strip()

        approved_path = str(
            row.get(
                "Approved Taxonomy Output Path",
                ""
            )
        ).strip()

        (
            free_ok,
            free_result
        ) = copy_file(
            source_file,
            FREE_FORM_ROOT,
            free_path
        )

        (
            approved_ok,
            approved_result
        ) = copy_file(
            source_file,
            APPROVED_TAXONOMY_ROOT,
            approved_path
        )

        df.at[
            index,
            "Free Form Routed File"
        ] = free_result

        df.at[
            index,
            "Approved Routed File"
        ] = approved_result

        if free_ok and approved_ok:
            df.at[
                index,
                "Review Status"
            ] = "Routed"

            df.at[
                index,
                "Review Reason"
            ] = "Successfully routed"

            routed += 1

        else:
            routed_file = safe_copy(
                source_file,
                FAILED_FILES_ROOT,
                relative_path
            )

            df.at[
                index,
                "Approved Routed File"
            ] = routed_file

            df.at[
                index,
                "Review Status"
            ] = "Routing Failed"

            df.at[
                index,
                "Review Reason"
            ] = (
                "Invalid AI generated output path"
            )

            failed += 1

    except Exception as error:
        failed += 1

        df.at[
            index,
            "Review Status"
        ] = "Failed"

        df.at[
            index,
            "Review Reason"
        ] = str(error)


df.to_excel(
    OUTPUT_EXCEL,
    index=False
)


print("=" * 60)
print("FILE ROUTING COMPLETE")
print("=" * 60)
print(f"Total Files              : {total}")
print(f"Successfully Routed      : {routed}")
print(f"Low Confidence Files     : {low_confidence}")
print(f"Failed / Private Files   : {failed}")
print(f"Free Form Folder         : {FREE_FORM_ROOT.resolve()}")
print(f"Approved Folder          : {APPROVED_TAXONOMY_ROOT.resolve()}")
print(f"Low Confidence Folder    : {LOW_CONFIDENCE_ROOT.resolve()}")
print(f"Failed Files Folder      : {FAILED_FILES_ROOT.resolve()}")
print(f"Excel Output             : {OUTPUT_EXCEL}")
print("=" * 60)