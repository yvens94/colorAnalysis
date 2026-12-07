"""Armocromia label spaces. Dataset labels are Italian; English names are for display."""

SEASON_EN = {"primavera": "Spring", "estate": "Summer", "autunno": "Autumn", "inverno": "Winter"}

SEASONS = ["autunno", "estate", "inverno", "primavera"]

SUBTYPES = [
    "autunno/deep", "autunno/soft", "autunno/warm",
    "estate/cool", "estate/light", "estate/soft",
    "inverno/bright", "inverno/cool", "inverno/deep",
    "primavera/bright", "primavera/light", "primavera/warm",
]


# Season = temperature x value (paper Table 1).
TEMPERATURE = {"primavera": "warm", "autunno": "warm", "estate": "cool", "inverno": "cool"}
VALUE = {"primavera": "light", "estate": "light", "autunno": "deep", "inverno": "deep"}
VALUES = ["deep", "light"]


def season_from(temperature: str, value: str) -> str:
    return next(s for s in SEASONS if TEMPERATURE[s] == temperature and VALUE[s] == value)


def class_names(task: str) -> list[str]:
    if task == "season":
        return SEASONS
    if task == "subtype":
        return SUBTYPES
    if task == "value":
        return VALUES
    raise ValueError(f"unknown task {task!r}")


def label_of(row, task: str) -> str:
    if task == "season":
        return row["class"]
    if task == "value":
        return VALUE[row["class"]]
    return f"{row['class']}/{row['sub_class']}"


def display(name: str) -> str:
    """'autunno/deep' -> 'Autumn Deep', 'estate' -> 'Summer', 'deep' -> 'Deep'."""
    if name in VALUES:
        return name.capitalize()
    season, _, sub = name.partition("/")
    return f"{SEASON_EN[season]} {sub.capitalize()}".strip()


def season_of(subtype: str) -> str:
    return subtype.split("/")[0]
