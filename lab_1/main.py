import os

import func


def main() -> None:
    filename, filename_result = func.get_args()
    content = func.read_file(filename)

    if not content or not any(line.strip() for line in content):
        raise SystemExit("Error: file is missing, empty or data is corrupted.")

    if os.path.exists(filename_result) and os.path.samefile(filename, filename_result):
        raise SystemExit("Error: input and output files must be different.")

    func.process_people(content, filename_result)
    print(f"Result was recorded to {filename_result}")


if __name__ == "__main__":
    main()
