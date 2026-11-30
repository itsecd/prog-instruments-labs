"""Student grade statistics."""

import math
import sys


def summarize(grades):
    if len(grades) == 0:
        raise ValueError("At least one grade is required")
    for grade in grades:
        if isinstance(grade, bool) or not isinstance(grade, (int, float)):
            raise ValueError("Grades must be numbers")
        if not math.isfinite(grade) or grade < 0 or grade > 100:
            raise ValueError("Grades must be between 0 and 100")
    total = 0
    passed = 0
    failed = 0
    for grade in grades:
        total = total + grade
        if grade >= 60:
            passed = passed + 1
        if grade < 60:
            failed = failed + 1
    return {"average": total / len(grades), "passed": passed, "failed": failed}


def main(args):
    try:
        numbers = []
        for arg in args:
            numbers.append(float(arg))
        result = summarize(numbers)
        print(f"Average: {result['average']:.2f}")
        print(f"Passed: {result['passed']}")
        print(f"Failed: {result['failed']}")
        return 0
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
