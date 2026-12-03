"""Sharing models between sandboxes (DESIGN.md section 11, "Sharing models").

A model leaves its sandbox as one record (GET /models/{name}/export): its card, its .joblib file in base64, the
file's sha256, and the library versions that saved it. It enters another sandbox through the load operator, which
checks the record, the hash and the versions, unpickles the file, and checks that the file holds the model the card
describes. Any algorithm can be shared: linear, gbr, mlp, and models adapted from them.

Unpickling the file runs code written by the exporting sandbox. That is accepted because every run of the sandbox
is isolated; the hash only shows the file was not damaged on the way, not who made it.
"""

import base64
import binascii
import hashlib
import io
from datetime import UTC, datetime
from typing import Any

import joblib
from pydantic import ValidationError

from src.exceptions import ChainError
from src.ml.features import ColumnSpec
from src.ml.trained import TrainedModel
from src.models.model_record import FORMAT, ModelRecord
from src.models.rows import Row
from src.store.model_store import check_name, library_versions

MAX_ERRORS = 3
_NOT_CARD = ("format", "file", "sha256", "export")


def shareable(card: dict[str, Any]) -> bool:
    """Whether a model can be exported, from its card: any model with a recipe (a card without one is a model of
    fit, which is gone)."""
    return "recipe" in card


def export_record(card: dict[str, Any], file: bytes) -> dict[str, Any]:
    """The model as one record: its card and its file."""
    return {
        "format": FORMAT,
        **card,
        "saved_with": card.get("saved_with") or library_versions(),
        "file": base64.b64encode(file).decode("ascii"),
        "sha256": hashlib.sha256(file).hexdigest(),
    }


def model_from_record(record: Row, name: str | None = None) -> TrainedModel:
    """The model a record holds, to be saved as `name` (default: the name in the record), with kind "loaded".

    Its card is the card of the record, with where it comes from: source_model is the name in the record; rows,
    first_ts, last_ts and the scores describe its training in the sandbox that exported it. The recipe is checked
    here for its shape only; the load operator checks its steps as a chain.
    """
    try:
        checked = ModelRecord.model_validate(record)
    except ValidationError as error:
        raise ChainError(f"the record is not a model that can be loaded: {_describe(error)}") from None
    output = check_name(name or checked.name)
    _check_versions(checked)
    stored = _unpickle(_file_of(checked))
    spec = stored["spec"]
    if spec.target != checked.target or list(spec.features) != checked.features:
        raise ChainError("the file and the card disagree on the model's target or features")
    card = {key: value for key, value in record.items() if key not in _NOT_CARD}
    card.update(name=output, kind="loaded", source_model=checked.name,
                created_at=datetime.now(UTC).isoformat(timespec="seconds"))  # fmt: skip
    return TrainedModel(output, stored["estimator"], spec, card)


def _file_of(record: ModelRecord) -> bytes:
    try:
        file = base64.b64decode(record.file, validate=True)
    except (binascii.Error, ValueError):
        raise ChainError("the file of the record is not base64") from None
    if hashlib.sha256(file).hexdigest() != record.sha256:
        raise ChainError("the file does not match its sha256: it was changed or damaged on the way")
    return file


def _check_versions(record: ModelRecord) -> None:
    """A file pickled by another scikit-learn version (major.minor) may not load, or may predict differently."""
    theirs, ours = record.saved_with.scikit_learn, library_versions()["scikit-learn"]
    if theirs.split(".")[:2] != ours.split(".")[:2]:
        raise ChainError(f"the model was saved with scikit-learn {theirs}; this sandbox has {ours}")


def _unpickle(file: bytes) -> dict[str, Any]:
    try:
        stored = joblib.load(io.BytesIO(file))
    except Exception as error:  # a file that is not a joblib file can fail in many ways
        raise ChainError(f"the file cannot be read as a model: {type(error).__name__}") from None
    if (
        not isinstance(stored, dict)
        or not isinstance(stored.get("spec"), ColumnSpec)
        or not callable(getattr(stored.get("estimator"), "predict", None))
    ):
        raise ChainError("the file does not hold a model: an estimator and its inputs")
    return stored


def _describe(error: ValidationError) -> str:
    """The first problems, each as "<field>: <problem>"."""
    problems = []
    for item in error.errors()[:MAX_ERRORS]:
        place = ".".join(str(part) for part in item["loc"])
        problem = str(item["msg"]).removeprefix("Value error, ")
        problems.append(f"{place}: {problem}" if place else problem)
    return "; ".join(problems)
