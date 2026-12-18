"""Generate SVG charts from saved profiling results."""

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent / "results"


def extract(filename, pattern):
    text = (ROOT / filename).read_text(encoding="utf-8")
    return [float(value) for value in re.findall(pattern, text)]


def main():
    before = extract("before.txt", r"Median time: ([\d.]+)")
    after = extract("after.txt", r"Median time: ([\d.]+)")

    panels = [
        (
            "Execution time (ms)",
            [value * 1000 for value in before],
            [value * 1000 for value in after],
        ),
        (
            "Peak Python memory (MiB)",
            extract("before.txt", r"Peak Python memory: ([\d.]+)"),
            extract("after.txt", r"Peak Python memory: ([\d.]+)"),
        ),
        (
            "Peak process RSS (MiB)",
            extract("rss.txt", r"Before RSS: ([\d.]+)"),
            extract("rss.txt", r"After RSS: ([\d.]+)"),
        ),
    ]

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'width="880" height="620" viewBox="0 0 880 620">',
        '<rect width="880" height="620" fill="white"/>',
        '<g font-family="Arial, sans-serif" fill="#172033">',
        '<text x="24" y="32" font-size="22" font-weight="bold">'
        'Expense Tracker: performance comparison</text>',
        '<rect x="24" y="48" width="16" height="12" fill="#64748b"/>',
        '<text x="48" y="59" font-size="13">Before</text>',
        '<rect x="130" y="48" width="16" height="12" fill="#16803c"/>',
        '<text x="154" y="59" font-size="13">After</text>',
    ]

    for index, (title, old, new) in enumerate(panels):
        assert len(old) == len(new) == 2

        top = 90 + index * 175
        scale = max(old + new)

        svg.append(
            f'<text x="24" y="{top}" font-size="17" '
            f'font-weight="bold">{title}</text>'
        )

        for group, name in enumerate(("Category", "Month")):
            y = top + 20 + group * 56

            svg.append(
                f'<text x="24" y="{y + 22}" '
                f'font-size="14">{name}</text>'
            )

            for offset, value, color in (
                (0, old[group], "#64748b"),
                (22, new[group], "#16803c"),
            ):
                width = value / scale * 580
                bar_y = y + offset

                svg.append(
                    f'<rect x="145" y="{bar_y}" '
                    f'width="{width:.2f}" height="16" '
                    f'rx="2" fill="{color}"/>'
                )

                svg.append(
                    f'<text x="745" y="{bar_y + 13}" '
                    f'font-size="13">{value:.2f}</text>'
                )

    svg.extend(["</g>", "</svg>"])

    path = ROOT / "comparison.svg"
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")
    print(f"Chart created: {path.name}")


if __name__ == "__main__":
    main()
