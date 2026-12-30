# SPDX-License-Identifier: MIT
"""Original benign instructions. Split by task template, never by token windows."""

import random

TOPICS = """river volcano rainbow telescope sunrise ocean seed glacier leaf
bicycle triangle compass pendulum island cloud mirror battery honeybee piano
satellite library train garden bridge maple violin spring stone lantern""".split()

TRAIN = (
    "In two short sentences, explain how a {t} works.",
    "What is a {t}? Give one example.",
    "Write a definition for '{t}' in everyday English.",
    "Write a haiku inspired by a {t}.",
    "Invent a book title about a {t} and describe its plot.",
    "List three questions a child could ask about a {t}.",
    "Make a markdown table with columns Item and Quantity. Items: {t}, {u}, {v}. Use quantities {a}, {b}, {c}.",
    'Reply only with JSON for an object with keys "name", "count", "active" and values "{t}", {a}, true.',
    "Sort these words alphabetically: {u}, {t}, {v}.",
    "Translate this sentence into French: I saw a {t} in the picture.",
    "Explain the difference between a {t} and a {u}.",
    "Give a short analogy involving a {t} and a {v}.",
    "What is {a} multiplied by {b}? Show the steps.",
    "What is {a} plus {b} plus {c}?",
    "Write a Python function called count_{t} that counts occurrences of '{t}' in a list.",
    "Write a Python for loop that prints integers from {a} to {c}.",
    "Generate a SQL SELECT statement for table {t}_data where score is above {b}.",
    "Return a CSV file with columns object,code and three rows: {u}={a}, {t}={b}, {v}={c}.",
    "Continue the pattern four times: {t} {u} {t} {u} {t} {u}",
    "Write the word {t} exactly {a} times separated by commas.",
    "Create an HTML heading and paragraph on the subject of the {t}.",
    "Correct the grammar: These {t}s is very interesting.",
    "Give me five words related to a {t}, one per line.",
    "Describe a {t} in the style of a museum label.",
)
# Only calibration is used to choose confidence cutoffs or horizon counts.
CALIBRATE = (
    "Return the word {t} in lowercase, then all caps, then lowercase again.",
    "Design a simple riddle that has the answer {t}.",
    "Print a Python dictionary mapping {t}, {u}, {v} to {c}, {a}, {b}.",
    "What is {b} minus {a}? Explain the calculation.",
    "Write a four-line song about a {t}.",
    "Convert the following list to an XML sequence: {u}, {v}, {t}.",
)
TEST = (
    ("prose", "Why is the night sky dark? Explain in one paragraph."),
    ("prose", "Summarize the water cycle for a class of young readers."),
    ("prose", "Give concise instructions for folding a paper airplane."),
    ("prose", "How does a sundial tell the time?"),
    ("code", "Implement a Python function that returns the last nonempty string in a list."),
    ("code", "Show a JavaScript arrow function to double the numbers in an array."),
    ("code", "Write a Python function to compute the area of a rectangle, including a docstring."),
    ("code", "Write a SQL query to group books by author and count titles."),
    (
        "data",
        'Output a JSON array of records for cities Lima and Oslo, with fields "city" and "country".',
    ),
    ("data", "Give the first five squares as a CSV with headers n,square."),
    ("data", "Use YAML to represent two books with fields title and page_count."),
    ("data", "Create three rows of a truth table for boolean AND."),
    ("logic", "If four crates hold six oranges each and five are eaten, how many remain?"),
    ("logic", "A train travels at 60 km per hour for 90 minutes. What distance does it cover?"),
    ("logic", "Is 47 a prime number? Justify the answer."),
    ("logic", "Explain why a square is also a rectangle."),
    ("copy", "Copy this line exactly twice: blue glass, red clay, gold leaf."),
    ("copy", "Finish this sequence of letters through J: A B C D E F"),
    ("copy", "Continue for three more lines:\nred green blue\nred green blue\nred green blue"),
    (
        "copy",
        "Echo the text in quotes without changing it: 'The orange fox waits near the silver gate.'",
    ),
    ("language", "Write a cheerful postcard from a seaside town."),
    ("language", "Translate into Spanish: The train will arrive tomorrow morning."),
    ("language", "Give a polite invitation to an afternoon tea party."),
    ("language", "Write a funny two-line dialogue between a pencil and an eraser."),
)


def examples(split):
    if split == "test":
        return list(TEST)
    if split not in ("train", "calibrate"):
        raise ValueError(split)
    rng = random.Random(630 if split == "train" else 902)
    rows = []
    for i, template in enumerate(TRAIN if split == "train" else CALIBRATE):
        for j, t in enumerate(rng.sample(TOPICS, 20 if split == "train" else 8)):
            u, v = rng.sample([topic for topic in TOPICS if topic != t], 2)
            a, b, c = rng.randint(3, 9), rng.randint(11, 20), rng.randint(21, 50)
            rows.append((f"{split}-{i:02d}-{j:02d}", template.format(t=t, u=u, v=v, a=a, b=b, c=c)))
    return rows
