"""Calculate simple statistics for a collection of student grades."""

import math
import sys

PASSING_GRADE = 60
MIN_GRADE = 0
MAX_GRADE = 100


def _validate_grades(grades):
    if not grades:
        raise ValueError("At least one grade is required")
    for grade in grades:
        if isinstance(grade, bool) or not isinstance(grade, (int, float)):
            raise ValueError("Grades must be numbers")
        if not math.isfinite(grade) or grade < MIN_GRADE or grade > MAX_GRADE:
            raise ValueError("Grades must be between 0 and 100")


def summarize(grades):
    """Return the average and counts of passing and failing grades."""
    _validate_grades(grades)
    passed = sum(grade >= PASSING_GRADE for grade in grades)
    return {
        "average": sum(grades) / len(grades),
        "passed": passed,
        "failed": len(grades) - passed,
    }


def main(args):
    try:
        grades = [float(arg) for arg in args]
        result = summarize(grades)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Average: {result['average']:.2f}")
    print(f"Passed: {result['passed']}")
    print(f"Failed: {result['failed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
