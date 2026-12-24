"""Reproducible, conservative cleaning for the Telco churn CSV."""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

if __package__:
    from .data_validation import DEFAULT_DATA_PATH, EXPECTED_CATEGORIES
else:
    from data_validation import DEFAULT_DATA_PATH, EXPECTED_CATEGORIES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_telco.csv"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "data_cleaning.md"
TARGET_COLUMN = "Churn"
IDENTIFIER_COLUMN = "customerID"
KNOWN_NUMERIC_COLUMNS = frozenset(
    {"SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"}
)


@dataclass(frozen=True)
class CleaningSummary:
    source_path: str
    output_path: str
    rows_before: int
    rows_after: int
    columns_before: int
    columns_after: int
    missing_values_before: dict[str, int]
    blank_strings_before: dict[str, int]
    duplicate_rows_before: int
    duplicate_rows_after: int
    identifier_column: str | None
    duplicate_identifiers_before: int | None
    numeric_values_converted: dict[str, int]
    blank_values_converted_to_missing: dict[str, int]
    categorical_whitespace_normalized: dict[str, int]
    unexpected_categories: dict[str, tuple[str, ...]]
    invalid_domain_value_counts: dict[str, int]
    missing_values_after: dict[str, int]
    target_column: str | None
    target_preserved: bool


@dataclass(frozen=True)
class CleaningResult:
    data: pd.DataFrame
    summary: CleaningSummary


def load_raw_dataset(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load CSV cells as found, preserving blank strings for explicit handling."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input dataset file not found: {path}")

    try:
        frame = pd.read_csv(path, keep_default_na=False)
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"Input dataset is empty: {path}") from error

    if frame.empty:
        raise ValueError(f"Input dataset contains a header but no records: {path}")
    if not frame.columns.is_unique:
        raise ValueError(f"Input dataset has duplicate column names: {path}")
    return frame


def _blank_mask(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.strip()
    return text.notna() & text.eq("")


def _count_blank_strings(frame: pd.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {}
    for column in frame.columns:
        values = frame[column]
        if not (
            pd.api.types.is_object_dtype(values.dtype)
            or pd.api.types.is_string_dtype(values.dtype)
            or isinstance(values.dtype, pd.CategoricalDtype)
        ):
            continue
        count = int(
            values.dropna()
            .map(lambda value: isinstance(value, str) and not value.strip())
            .sum()
        )
        if count:
            counts[column] = count
    return counts


def _normalize_known_categories(
    raw: pd.DataFrame,
    cleaned: pd.DataFrame,
) -> tuple[dict[str, int], dict[str, tuple[str, ...]], dict[str, int]]:
    normalized_counts: dict[str, int] = {}
    unexpected_categories: dict[str, tuple[str, ...]] = {}
    blank_counts: dict[str, int] = {}

    for column, expected_values in EXPECTED_CATEGORIES.items():
        if column not in raw.columns:
            continue

        values = raw[column].astype("string")
        stripped = values.str.strip()
        blank = values.notna() & stripped.eq("")
        known_after_trim = stripped.isin(expected_values)
        can_normalize = (
            values.notna()
            & ~blank
            & values.ne(stripped)
            & known_after_trim
        )

        if column == TARGET_COLUMN:
            unexpected = sorted(
                set(values.dropna().astype(str)) - expected_values
            )
        else:
            if blank.any():
                cleaned[column] = values.mask(blank, pd.NA)
                blank_counts[column] = int(blank.sum())
            if can_normalize.any():
                if column not in blank_counts:
                    cleaned[column] = values
                cleaned[column] = cleaned[column].mask(
                    can_normalize, stripped
                )
                normalized_counts[column] = int(can_normalize.sum())
            observed = stripped[values.notna() & ~blank]
            unexpected = sorted(set(observed.astype(str)) - expected_values)

        if unexpected:
            unexpected_categories[column] = tuple(unexpected)

    return normalized_counts, unexpected_categories, blank_counts


def _convert_numeric_columns(
    raw: pd.DataFrame,
    cleaned: pd.DataFrame,
    target_column: str | None,
) -> tuple[dict[str, int], dict[str, int]]:
    converted_counts: dict[str, int] = {}
    blank_counts: dict[str, int] = {}

    for column in raw.columns:
        if column == target_column:
            continue

        values = raw[column]
        text = values.astype("string").str.strip()
        blank = text.notna() & text.eq("")
        nonblank = text.notna() & ~blank
        parsed = pd.to_numeric(text.mask(blank), errors="coerce")

        numeric_candidate = (
            column in KNOWN_NUMERIC_COLUMNS
            or is_numeric_dtype(values.dtype)
            or (
                nonblank.any()
                and parsed.loc[nonblank].notna().all()
            )
        )
        if not numeric_candidate:
            continue

        finite_values = np.isfinite(
            parsed.to_numpy(dtype="float64", na_value=np.nan)
        )
        finite = pd.Series(finite_values, index=parsed.index)
        invalid = nonblank & (parsed.isna() | ~finite)
        if invalid.any():
            examples = sorted(set(text.loc[invalid].astype(str)))[:5]
            raise ValueError(
                f"Column {column!r} contains "
                f"{int(invalid.sum())} nonnumeric or non-finite values; "
                f"examples: {examples}"
            )

        cleaned[column] = parsed.astype("Float64") if blank.any() else parsed
        converted_counts[column] = int(nonblank.sum())
        if blank.any():
            blank_counts[column] = int(blank.sum())

    return converted_counts, blank_counts


def _invalid_domain_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {}
    if "SeniorCitizen" in frame.columns:
        counts["SeniorCitizen outside {0, 1}"] = int(
            (~frame["SeniorCitizen"].isin([0, 1])).sum()
        )
    if "tenure" in frame.columns:
        tenure = pd.to_numeric(frame["tenure"], errors="coerce")
        counts["tenure below 0"] = int((tenure < 0).sum())
    if "MonthlyCharges" in frame.columns:
        charges = pd.to_numeric(frame["MonthlyCharges"], errors="coerce")
        counts["MonthlyCharges below 0"] = int((charges < 0).sum())
    return counts


def clean_dataframe(frame: pd.DataFrame) -> CleaningResult:
    """Clean values conservatively while preserving all rows and the target."""
    if frame.empty:
        raise ValueError("Cannot clean a dataset with no records.")
    if not frame.columns.is_unique:
        raise ValueError("Cannot clean a dataset with duplicate column names.")

    original = frame.copy(deep=True)
    cleaned = frame.copy(deep=True)
    target_column = TARGET_COLUMN if TARGET_COLUMN in frame.columns else None
    identifier_column = (
        IDENTIFIER_COLUMN if IDENTIFIER_COLUMN in frame.columns else None
    )
    missing_before = {
        column: int(count)
        for column, count in original.isna().sum().items()
        if count
    }
    blank_strings_before = _count_blank_strings(original)
    duplicate_rows_before = int(original.duplicated().sum())
    duplicate_identifiers_before = (
        int(original[identifier_column].duplicated().sum())
        if identifier_column is not None
        else None
    )

    category_whitespace, unexpected_categories, category_blanks = (
        _normalize_known_categories(original, cleaned)
    )
    numeric_conversions, numeric_blanks = _convert_numeric_columns(
        original, cleaned, target_column
    )
    blank_values_converted = dict(category_blanks)
    blank_values_converted.update(numeric_blanks)

    if target_column is not None and not cleaned[target_column].equals(
        original[target_column]
    ):
        raise RuntimeError("The target column was unexpectedly modified.")

    summary = CleaningSummary(
        source_path="",
        output_path="",
        rows_before=len(original),
        rows_after=len(cleaned),
        columns_before=len(original.columns),
        columns_after=len(cleaned.columns),
        missing_values_before=missing_before,
        blank_strings_before=blank_strings_before,
        duplicate_rows_before=duplicate_rows_before,
        duplicate_rows_after=int(cleaned.duplicated().sum()),
        identifier_column=identifier_column,
        duplicate_identifiers_before=duplicate_identifiers_before,
        numeric_values_converted=numeric_conversions,
        blank_values_converted_to_missing=blank_values_converted,
        categorical_whitespace_normalized=category_whitespace,
        unexpected_categories=unexpected_categories,
        invalid_domain_value_counts=_invalid_domain_counts(cleaned),
        missing_values_after={
            column: int(count)
            for column, count in cleaned.isna().sum().items()
            if count
        },
        target_column=target_column,
        target_preserved=target_column is not None,
    )
    return CleaningResult(data=cleaned, summary=summary)


def _format_counts(counts: dict[str, int]) -> str:
    nonzero_counts = {key: value for key, value in counts.items() if value}
    if not nonzero_counts:
        return "None (0)"
    return ", ".join(f"`{key}`: {value}" for key, value in nonzero_counts.items())


def _format_value_map(values: dict[str, int]) -> str:
    if not values:
        return "None"
    return ", ".join(f"`{key}`: {value}" for key, value in values.items())


def _render_cleaning_report(summary: CleaningSummary) -> str:
    category_lines = (
        "\n".join(
            f"- `{column}`: {', '.join(repr(value) for value in values)}"
            for column, values in summary.unexpected_categories.items()
        )
        or "- None found."
    )
    domain_lines = (
        "\n".join(
            f"- {rule}: {count}"
            for rule, count in summary.invalid_domain_value_counts.items()
        )
        or "- No domain checks applied."
    )

    return f"""# Data cleaning summary

## Input and output

- Input: `{summary.source_path}`
- Output: `{summary.output_path}`
- Rows: {summary.rows_before} before, {summary.rows_after} after
- Columns: {summary.columns_before} before, {summary.columns_after} after
- Rows or columns deleted: 0
- Target: `{summary.target_column or 'not present'}`; preserved unchanged and not transformed as a feature

## Initial quality checks

- Null/missing values: {_format_counts(summary.missing_values_before)}
- Blank/whitespace-only strings: {_format_counts(summary.blank_strings_before)}
- Exact duplicate rows: {summary.duplicate_rows_before}
- Duplicate `{summary.identifier_column or 'identifier column'}` values: {summary.duplicate_identifiers_before if summary.duplicate_identifiers_before is not None else 'identifier column not present'}
- Unexpected categorical values:
{category_lines}

## Cleaning decisions and counts

- Numeric conversion: {_format_value_map(summary.numeric_values_converted)} nonblank values converted/validated per column.
- Blank numeric values represented as missing: {_format_value_map(summary.blank_values_converted_to_missing)}.
- Known categorical values trimmed: {_format_value_map(summary.categorical_whitespace_normalized)}.
- Exact duplicate rows after cleaning: {summary.duplicate_rows_after}; duplicate rows and identifiers are reported, never dropped.
- Missing values in the cleaned data: {_format_counts(summary.missing_values_after)}
- Domain-check counts (reported, not silently corrected):
{domain_lines}

`TotalCharges` blanks are represented as missing numeric values (`<NA>` in
memory and blank cells in CSV). They are not imputed, and their records remain
in the output. Known category labels are trimmed only when the trimmed text
matches a recognized label. Unknown labels are retained and listed for review.
Nonblank invalid or non-finite values in numeric candidate columns cause a
clear error instead of being silently coerced to missing.

The original CSV is read-only. This step does not encode categories, scale
features, select model inputs, or train a model.
"""


def clean_dataset_file(
    input_path: str | Path = DEFAULT_DATA_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    report_path: str | Path = DEFAULT_REPORT_PATH,
) -> CleaningSummary:
    """Clean a CSV and write a separate processed CSV and Markdown report."""
    source = Path(input_path)
    destination = Path(output_path)
    report_destination = Path(report_path)
    if source.resolve() == destination.resolve():
        raise ValueError("Output path must not overwrite the original CSV.")
    if source.resolve() == report_destination.resolve():
        raise ValueError("Report path must not overwrite the original CSV.")
    if destination.resolve() == report_destination.resolve():
        raise ValueError("CSV output and report paths must be different.")

    raw = load_raw_dataset(source)
    result = clean_dataframe(raw)
    summary = replace(
        result.summary,
        source_path=str(source.resolve()),
        output_path=str(destination.resolve()),
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    report_destination.parent.mkdir(parents=True, exist_ok=True)
    result.data.to_csv(destination, index=False)
    report_destination.write_text(
        _render_cleaning_report(summary),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    summary = clean_dataset_file()
    logging.info(
        "Cleaned %s rows; wrote %s",
        summary.rows_after,
        summary.output_path,
    )
    logging.info("Cleaning report written to %s", DEFAULT_REPORT_PATH)
    logging.info(
        "Blank values represented as missing: %s",
        _format_value_map(summary.blank_values_converted_to_missing),
    )


if __name__ == "__main__":
    main()
