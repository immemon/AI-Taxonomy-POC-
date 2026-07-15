import os
import sys
import subprocess
import tempfile
from pathlib import Path


PROJECT_FOLDER = Path(__file__).resolve().parent

DATA_FOLDER = PROJECT_FOLDER / "data"
TAXONOMY_EXCEL = PROJECT_FOLDER / "meta_data.xlsx"


def ask_output_folder() -> Path:
    """
    Ask the user where the final routed files and final Excel report
    should be stored.
    """

    while True:
        user_input = input(
            "\nEnter the folder path where final taxonomy results "
            "should be saved:\n> "
        ).strip()

        # Remove quotation marks that may be included when a Windows
        # path is copied.
        user_input = user_input.strip('"').strip("'")

        if not user_input:
            print("The output path cannot be empty.")
            continue

        output_folder = Path(user_input).expanduser()

        try:
            output_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            return output_folder.resolve()

        except Exception as error:
            print(f"Unable to use this folder: {error}")


def run_script(
    script_name: str,
    environment: dict
) -> None:
    """
    Run one pipeline script using the current Python interpreter.
    """

    script_path = PROJECT_FOLDER / script_name

    if not script_path.exists():
        raise FileNotFoundError(
            f"Required script was not found: {script_path}"
        )

    print("\n" + "=" * 60)
    print(f"RUNNING: {script_name}")
    print("=" * 60)

    subprocess.run(
        [
            sys.executable,
            str(script_path)
        ],
        cwd=str(PROJECT_FOLDER),
        env=environment,
        check=True
    )


def main() -> None:
    """
    Run the complete taxonomy pipeline.

    Intermediate previews and Excel files are stored inside a
    TemporaryDirectory and are deleted automatically after the
    pipeline finishes.
    """

    if not DATA_FOLDER.exists():
        raise FileNotFoundError(
            f"Data folder was not found: {DATA_FOLDER}"
        )

    if not TAXONOMY_EXCEL.exists():
        raise FileNotFoundError(
            f"Taxonomy Excel file was not found: {TAXONOMY_EXCEL}"
        )

    final_output_folder = ask_output_folder()

    print("\n" + "=" * 60)
    print("AI TAXONOMY PROCESSING")
    print("=" * 60)
    print(f"Project folder     : {PROJECT_FOLDER}")
    print(f"Input data folder  : {DATA_FOLDER}")
    print(f"Taxonomy Excel     : {TAXONOMY_EXCEL}")
    print(f"Final output folder: {final_output_folder}")
    print("=" * 60)

    final_routing_excel = (
        final_output_folder
        / "files_metadata_with_routing_results.xlsx"
    )

    # Everything inside this temporary folder is automatically
    # deleted when the with-block finishes.
    with tempfile.TemporaryDirectory(
        prefix="ai_taxonomy_"
    ) as temporary_directory:

        temporary_folder = Path(temporary_directory)

        preview_folder = (
            temporary_folder
            / "first_page_previews"
        )

        metadata_excel = (
            temporary_folder
            / "files_metadata.xlsx"
        )

        title_excel = (
            temporary_folder
            / "files_metadata_with_titles.xlsx"
        )

        taxonomy_paths_excel = (
            temporary_folder
            / "files_metadata_with_taxonomy_paths.xlsx"
        )

        preview_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        print(f"\nTemporary folder: {temporary_folder}")

        # Copy the existing operating system environment.
        environment = os.environ.copy()

        # Source paths.
        environment["AI_DATA_FOLDER"] = str(DATA_FOLDER)

        environment["AI_TAXONOMY_EXCEL"] = str(
            TAXONOMY_EXCEL
        )

        # Temporary intermediate paths.
        environment["AI_PREVIEW_FOLDER"] = str(
            preview_folder
        )

        environment["AI_METADATA_EXCEL"] = str(
            metadata_excel
        )

        environment["AI_TITLES_EXCEL"] = str(
            title_excel
        )

        environment["AI_TAXONOMY_PATHS_EXCEL"] = str(
            taxonomy_paths_excel
        )

        # Final output paths.
        environment["AI_FINAL_OUTPUT_FOLDER"] = str(
            final_output_folder
        )

        environment["AI_ROUTING_EXCEL"] = str(
            final_routing_excel
        )

        try:
            run_script(
                "metadata.py",
                environment
            )

            run_script(
                "document_title_extractor.py",
                environment
            )

            run_script(
                "taxonomy_path_generator.py",
                environment
            )

            run_script(
                "file_router.py",
                environment
            )

        except subprocess.CalledProcessError as error:
            print("\n" + "=" * 60)
            print("PROCESSING FAILED")
            print("=" * 60)
            print(
                "One of the processing scripts stopped with "
                f"exit code {error.returncode}."
            )
            print(
                "Temporary files will still be deleted "
                "automatically."
            )
            raise

    print("\n" + "=" * 60)
    print("PROCESSING COMPLETE")
    print("=" * 60)
    print(f"Final output folder: {final_output_folder}")
    print(f"Final Excel report : {final_routing_excel}")
    print(
        "Temporary previews and intermediate Excel files "
        "were deleted automatically."
    )
    print("=" * 60)


if __name__ == "__main__":
    main()