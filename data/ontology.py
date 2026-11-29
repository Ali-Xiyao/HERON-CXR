"""Five progression classes and the six target findings in their experimental order."""

CLASSES: tuple[str, ...] = ("Stable", "Improved", "Worse", "New", "Resolved")
CLASS_INDEX = {name: i for i, name in enumerate(CLASSES)}
PERMUTATION: tuple[int, ...] = (
    CLASS_INDEX["Stable"],
    CLASS_INDEX["Worse"],
    CLASS_INDEX["Improved"],
    CLASS_INDEX["Resolved"],
    CLASS_INDEX["New"],
)
FINDINGS: tuple[str, ...] = (
    "Atelectasis",
    "Consolidation",
    "Pulmonary Edema/Hazy Opacity",
    "Pleural Effusion",
    "Pneumonia",
    "Pneumothorax",
)
FINDING_INDEX = {name: i for i, name in enumerate(FINDINGS)}
TEXT_WIDTH = 512
