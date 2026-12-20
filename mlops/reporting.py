"""Small Markdown formatting helper for reproducible reports."""


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(value) for value in values) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers))] + [line(row) for row in rows])
