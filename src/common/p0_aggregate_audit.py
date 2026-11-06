"""Aggregate-only real-data audit for the P0 episode migration.

Do not import this module from model code.  It is a researcher-invoked gate and
prints counts/rates only: no identifiers, keys, dates, rows, examples, or heads.
This command must pass before preprocessing or training is attempted.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from p0_episode import (
    build_nested_patient_fold_map,
    print_fold_outcome_summary,
    validate_patient_fold_map,
)


DEVELOPMENT_START = pd.Timestamp("2016-01-01")
DEVELOPMENT_END = pd.Timestamp("2025-12-31")
SURGERY_TYPE_MAP = {1: "DG_PPG", 2: "TG_PG", 3: "TG_PG", 4: "DG_PPG"}
REQUIRED_MODALITY_NAMES = frozenset({"stage12", "stage2_db", "static_text"})
REQUIRED_POD_MODALITY_NAMES = frozenset({"pod_text"})
REQUIRED_DISAMBIGUATOR_ROLES = frozenset(
    {"surgery_datetime", "or_case_id", "admission_id"}
)


@dataclass
class AuditState:
    blockers: int = 0

    def block(self, count: int = 1) -> None:
        self.blockers += int(count > 0)


def emit(context: str, **metrics: int | float) -> None:
    rendered = []
    for name, value in metrics.items():
        if isinstance(value, float):
            rendered.append(f"{name}={value:.6f}")
        else:
            rendered.append(f"{name}={int(value)}")
    print(f"[{context}] " + ", ".join(rendered))


def load_table(path: Path, *, patient_col: str) -> pd.DataFrame:
    suffix = path.suffix.lower()
    patient_dtypes = {patient_col: "string", "patient_id": "string"}
    if suffix == ".csv":
        return pd.read_csv(path, dtype=patient_dtypes, low_memory=False)
    if suffix in {".pkl", ".pickle"}:
        return pd.read_pickle(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, dtype=patient_dtypes)
    raise ValueError("unsupported audit input format")


def canonicalize_for_audit(
    frame: pd.DataFrame,
    *,
    patient_col: str,
    surgery_date_col: str,
    context: str,
    state: AuditState,
    block_episode_duplicates: bool = True,
) -> pd.DataFrame:
    missing_columns = int(patient_col not in frame.columns) + int(
        surgery_date_col not in frame.columns
    )
    if missing_columns:
        emit(context, rows=len(frame), missing_component_columns=missing_columns)
        state.block(missing_columns)
        return frame.assign(patient_id=pd.NA, index_surgery_date=pd.NaT, episode_key=pd.NA)

    out = frame.copy()
    raw_patient = out[patient_col]
    patient = raw_patient.astype("string")
    stripped_patient = patient.str.strip()
    surgery_date = pd.to_datetime(out[surgery_date_col], errors="coerce")
    missing_patient = int(raw_patient.isna().sum())
    blank_patient = int(stripped_patient.fillna("").eq("").sum())
    non_string_patient = int(
        (raw_patient.notna() & ~raw_patient.map(lambda value: isinstance(value, str))).sum()
    )
    outer_whitespace_patient = int(
        (patient.notna() & patient.ne(stripped_patient)).fillna(False).sum()
    )
    numeric_date_component = int(
        (
            out[surgery_date_col].notna()
            & out[surgery_date_col].map(
                lambda value: isinstance(value, (int, float, np.number))
                and not isinstance(value, (bool, np.bool_))
            )
        ).sum()
    )
    missing_date = int(out[surgery_date_col].isna().sum())
    invalid_date = int((out[surgery_date_col].notna() & surgery_date.isna()).sum())
    outside_development = int(
        (~surgery_date.between(DEVELOPMENT_START, DEVELOPMENT_END) & surgery_date.notna()).sum()
    )
    out["patient_id"] = patient
    out["index_surgery_date"] = surgery_date.dt.normalize()
    generated_episode_key = (
        patient + "|" + out["index_surgery_date"].dt.strftime("%Y-%m-%d")
    )
    existing_key_mismatch = 0
    if "episode_key" in out.columns:
        existing_key_mismatch = int(
            out["episode_key"]
            .astype("string")
            .ne(generated_episode_key)
            .fillna(True)
            .sum()
        )
    existing_alias_mismatch = 0
    if "_key" in out.columns:
        existing_alias_mismatch = int(
            out["_key"]
            .astype("string")
            .ne(generated_episode_key)
            .fillna(True)
            .sum()
        )
    out["episode_key"] = generated_episode_key
    out["_key"] = generated_episode_key
    duplicate_mask = out["episode_key"].duplicated(keep=False) & out["episode_key"].notna()
    duplicate_rows = int(duplicate_mask.sum())
    duplicate_groups = int(out.loc[duplicate_mask, "episode_key"].nunique())
    multiplicities = out["episode_key"].value_counts(dropna=True)
    max_multiplicity = int(multiplicities.max()) if not multiplicities.empty else 0
    emit(
        context,
        rows=len(out),
        patients=patient.nunique(dropna=True),
        episode_keys=out["episode_key"].nunique(dropna=True),
        missing_patient_id=missing_patient,
        blank_patient_id=blank_patient,
        non_string_patient_id=non_string_patient,
        outer_whitespace_patient_id=outer_whitespace_patient,
        numeric_index_surgery_date=numeric_date_component,
        missing_index_surgery_date=missing_date,
        invalid_index_surgery_date=invalid_date,
        outside_development_episodes=outside_development,
        existing_episode_key_mismatch=existing_key_mismatch,
        existing_legacy_alias_mismatch=existing_alias_mismatch,
        duplicate_episode_rows=duplicate_rows,
        duplicate_episode_groups=duplicate_groups,
        max_episode_multiplicity=max_multiplicity,
    )
    state.block(
        missing_patient
        + blank_patient
        + non_string_patient
        + outer_whitespace_patient
        + numeric_date_component
        + missing_date
        + invalid_date
        + outside_development
        + existing_key_mismatch
        + existing_alias_mismatch
        + (duplicate_rows if block_episode_duplicates else 0)
    )
    return out


def audit_disambiguators(
    labels: pd.DataFrame,
    candidate_columns: list[str],
    *,
    context: str,
) -> None:
    duplicate_mask = labels["episode_key"].duplicated(keep=False) & labels["episode_key"].notna()
    duplicate_rows = labels.loc[duplicate_mask]
    duplicate_groups = int(duplicate_rows["episode_key"].nunique())
    emit(context, same_day_duplicate_groups=duplicate_groups)
    for ordinal, column in enumerate(candidate_columns):
        exists = int(column in labels.columns)
        if not exists or duplicate_groups == 0:
            emit(
                f"{context}.candidate_{ordinal}",
                column_exists=exists,
                non_null_rows=0,
                resolved_groups=0,
                unresolved_groups=duplicate_groups,
            )
            continue
        grouped = duplicate_rows.groupby("episode_key", sort=False)[column]
        non_null_rows = int(duplicate_rows[column].notna().sum())
        resolved = int(
            grouped.apply(lambda s: s.notna().all() and s.nunique(dropna=True) == len(s)).sum()
        )
        emit(
            f"{context}.candidate_{ordinal}",
            column_exists=1,
            non_null_rows=non_null_rows,
            resolved_groups=resolved,
            unresolved_groups=duplicate_groups - resolved,
        )


def prepare_analysis_anchor(
    labels: pd.DataFrame,
    *,
    surgery_type_col: str,
    context: str,
    state: AuditState,
) -> pd.DataFrame:
    out = labels.copy()
    if surgery_type_col not in out.columns:
        source_column = "B_Type of operations(1)"
        if source_column not in out.columns:
            emit(context, missing_surgery_type_columns=2)
            state.block(1)
            return out.iloc[0:0].copy()
        out[surgery_type_col] = pd.to_numeric(
            out[source_column], errors="coerce"
        ).map(SURGERY_TYPE_MAP)
    known = out[surgery_type_col].isin(SURGERY_TYPE_MAP.values())
    unexpected = int((out[surgery_type_col].notna() & ~known).sum())
    emit(
        context,
        label_episodes=len(out),
        analysis_episodes=int(known.sum()),
        excluded_non_analysis_episodes=int((~known).sum()),
        unexpected_surgery_type=unexpected,
    )
    state.block(unexpected)
    return out.loc[known].copy()


def audit_episode_modality(
    labels: pd.DataFrame,
    modality: pd.DataFrame,
    *,
    context: str,
    patient_col: str,
    surgery_date_col: str,
    pod_level: bool,
    state: AuditState,
) -> None:
    resolved_patient_col = patient_col if patient_col in modality.columns else "patient_id"
    resolved_surgery_date_col = (
        surgery_date_col if surgery_date_col in modality.columns else "index_surgery_date"
    )
    components_available = (
        resolved_patient_col in modality.columns
        and resolved_surgery_date_col in modality.columns
    )
    if components_available or "episode_key" not in modality.columns:
        modality = canonicalize_for_audit(
            modality,
            patient_col=resolved_patient_col,
            surgery_date_col=resolved_surgery_date_col,
            context=f"{context}.identity",
            state=state,
            block_episode_duplicates=False,
        )
    else:
        modality = modality.copy()
        null_episode_keys = int(modality["episode_key"].isna().sum())
        alias_mismatch = 0
        if "_key" in modality.columns:
            alias_mismatch = int(
                modality["_key"]
                .astype("string")
                .ne(modality["episode_key"].astype("string"))
                .fillna(True)
                .sum()
            )
        emit(
            f"{context}.identity",
            rows=len(modality),
            component_verification_available=0,
            null_episode_keys=null_episode_keys,
            legacy_alias_mismatch=alias_mismatch,
        )
        state.block(null_episode_keys + alias_mismatch)

    keys = ["episode_key", "POD"] if pod_level else ["episode_key"]
    missing_key_columns = len(set(keys) - set(modality.columns))
    if missing_key_columns:
        emit(context, missing_key_columns=missing_key_columns)
        state.block(missing_key_columns)
        return
    null_key_rows = int(modality[keys].isna().any(axis=1).sum())
    duplicate_mask = modality.duplicated(keys, keep=False)
    duplicate_rows = int(duplicate_mask.sum())
    duplicate_groups = int(modality.loc[duplicate_mask, keys].value_counts().shape[0])
    label_duplicate_keys = set(
        labels.loc[labels["episode_key"].duplicated(keep=False), "episode_key"].dropna()
    )
    modality_duplicate_keys = set(
        modality.loc[modality["episode_key"].duplicated(keep=False), "episode_key"].dropna()
    )
    many_to_many_episode_groups = len(label_duplicate_keys & modality_duplicate_keys)

    label_keys = labels[["episode_key"]].drop_duplicates()
    modality_episode_keys = modality[["episode_key"]].drop_duplicates()
    relation = label_keys.merge(
        modality_episode_keys,
        on="episode_key",
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    matched = int(relation["_merge"].eq("both").sum())
    unmatched_labels = int(relation["_merge"].eq("left_only").sum())
    orphan_modality = int(relation["_merge"].eq("right_only").sum())
    emit(
        context,
        rows=len(modality),
        unique_episode_keys=modality["episode_key"].nunique(dropna=True),
        null_key_rows=null_key_rows,
        duplicate_key_rows=duplicate_rows,
        duplicate_key_groups=duplicate_groups,
        many_to_many_episode_groups=many_to_many_episode_groups,
        matched_label_episodes=matched,
        unmatched_label_episodes=unmatched_labels,
        orphan_modality_episodes=orphan_modality,
        coverage=matched / len(label_keys) if len(label_keys) else 0.0,
    )
    state.block(
        null_key_rows + duplicate_rows + orphan_modality + many_to_many_episode_groups
    )


def audit_modality_role_schema(
    name: str,
    modality: pd.DataFrame,
    *,
    context: str,
    state: AuditState,
) -> None:
    """Reject role/file swaps using source-confirmed, non-sensitive markers."""
    required_columns: set[str] = set()
    matching_feature_columns = 0
    missing_feature_groups = 0
    if name == "stage12":
        required_columns = {"Weight_preop"}
        matching_feature_columns = sum(
            int(
                column.startswith("BT_max_POD")
                or column.startswith("Weight_POD")
                or "_mean_POD" in column
            )
            for column in modality.columns
        )
        missing_feature_groups = int(matching_feature_columns == 0)
    elif name == "stage2_db":
        matching_feature_columns = sum(
            int(
                re.fullmatch(
                    r"pod[1-7]_(?:WBC|Hb|Albumin|BT_max)",
                    str(column),
                )
                is not None
            )
            for column in modality.columns
        )
        missing_feature_groups = int(matching_feature_columns == 0)
    elif name == "static_text":
        required_columns = {
            "text_surgery",
            "text_initial",
            "text_progress",
            "text_nursing",
        }
    elif name == "pod_text":
        required_columns = {"POD", "text_progress_pod", "text_nursing_pod"}

    missing_required_columns = len(required_columns - set(modality.columns))
    emit(
        context,
        rows=len(modality),
        columns=len(modality.columns),
        missing_required_columns=missing_required_columns,
        matching_feature_columns=matching_feature_columns,
        missing_feature_groups=missing_feature_groups,
    )
    state.block(missing_required_columns + missing_feature_groups)


def parse_named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    name, raw_path = value.split("=", 1)
    if not name or not raw_path:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, Path(raw_path)


def parse_named_column(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected ROLE=COLUMN")
    role, column = value.split("=", 1)
    if not role or not column:
        raise argparse.ArgumentTypeError("expected ROLE=COLUMN")
    return role, column


def validate_required_input_manifest(
    modalities: list[tuple[str, Path]],
    pod_modalities: list[tuple[str, Path]],
    candidate_columns: list[tuple[str, str]],
) -> bool:
    """Require every Stage 1--3 input class before any real table is opened."""
    modality_names = [name for name, _ in modalities]
    pod_modality_names = [name for name, _ in pod_modalities]
    candidate_roles = [role for role, _ in candidate_columns]
    required_modality_paths = [
        path.resolve(strict=False)
        for name, path in [*modalities, *pod_modalities]
        if name in REQUIRED_MODALITY_NAMES | REQUIRED_POD_MODALITY_NAMES
    ]
    required_candidate_targets = [
        column
        for role, column in candidate_columns
        if role in REQUIRED_DISAMBIGUATOR_ROLES
    ]
    missing_modalities = len(REQUIRED_MODALITY_NAMES - set(modality_names))
    missing_pod_modalities = len(
        REQUIRED_POD_MODALITY_NAMES - set(pod_modality_names)
    )
    missing_disambiguators = len(
        REQUIRED_DISAMBIGUATOR_ROLES - set(candidate_roles)
    )
    duplicate_names = (
        len(modality_names)
        - len(set(modality_names))
        + len(pod_modality_names)
        - len(set(pod_modality_names))
        + len(candidate_roles)
        - len(set(candidate_roles))
    )
    misplaced_modalities = len(
        REQUIRED_MODALITY_NAMES & set(pod_modality_names)
    ) + len(REQUIRED_POD_MODALITY_NAMES & set(modality_names))
    duplicate_required_paths = len(required_modality_paths) - len(
        set(required_modality_paths)
    )
    duplicate_candidate_targets = len(required_candidate_targets) - len(
        set(required_candidate_targets)
    )
    emit(
        "audit_input_manifest",
        required_modalities=len(REQUIRED_MODALITY_NAMES),
        missing_modalities=missing_modalities,
        required_pod_modalities=len(REQUIRED_POD_MODALITY_NAMES),
        missing_pod_modalities=missing_pod_modalities,
        required_disambiguators=len(REQUIRED_DISAMBIGUATOR_ROLES),
        missing_disambiguators=missing_disambiguators,
        duplicate_argument_names=duplicate_names,
        misplaced_modalities=misplaced_modalities,
        duplicate_required_paths=duplicate_required_paths,
        duplicate_candidate_targets=duplicate_candidate_targets,
    )
    return not (
        missing_modalities
        or missing_pod_modalities
        or missing_disambiguators
        or duplicate_names
        or misplaced_modalities
        or duplicate_required_paths
        or duplicate_candidate_targets
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="P0 aggregate-only episode audit")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--patient-col", default="환자번호")
    parser.add_argument("--surgery-date-col", default="수술일")
    parser.add_argument("--modality", action="append", default=[], type=parse_named_path)
    parser.add_argument("--pod-modality", action="append", default=[], type=parse_named_path)
    parser.add_argument(
        "--candidate-column", action="append", default=[], type=parse_named_column
    )
    parser.add_argument("--fold-map", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--label-col", default="ERAS_success")
    parser.add_argument("--surgery-type-col", default="surgery_type")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    state = AuditState()
    if not validate_required_input_manifest(
        args.modality,
        args.pod_modality,
        args.candidate_column,
    ):
        return 2
    labels = canonicalize_for_audit(
        load_table(args.labels, patient_col=args.patient_col),
        patient_col=args.patient_col,
        surgery_date_col=args.surgery_date_col,
        context="labels",
        state=state,
    )
    audit_disambiguators(
        labels,
        [column for _, column in args.candidate_column],
        context="same_day_disambiguation",
    )
    split_labels = prepare_analysis_anchor(
        labels,
        surgery_type_col=args.surgery_type_col,
        context="analysis_anchor",
        state=state,
    )

    missing_split_columns = int(args.label_col not in split_labels.columns) + int(
        args.surgery_type_col not in split_labels.columns
    )
    if missing_split_columns:
        emit("split_anchor", missing_split_columns=missing_split_columns)
        state.block(missing_split_columns)
    else:
        outcome = pd.to_numeric(split_labels[args.label_col], errors="coerce")
        missing_outcome = int(outcome.isna().sum())
        non_binary_outcome = int((outcome.notna() & ~outcome.isin([0, 1])).sum())
        emit(
            "split_anchor",
            episodes=len(split_labels),
            missing_outcome=missing_outcome,
            non_binary_outcome=non_binary_outcome,
            outcome_rate=outcome.mean(),
        )
        state.block(missing_outcome + non_binary_outcome)
        if not missing_outcome and not non_binary_outcome:
            split_labels[args.label_col] = outcome.astype(int)

    for name, path in args.modality:
        modality = load_table(path, patient_col=args.patient_col)
        audit_modality_role_schema(
            name,
            modality,
            context=f"modality.{name}.schema",
            state=state,
        )
        audit_episode_modality(
            labels,
            modality,
            context=f"modality.{name}",
            patient_col=args.patient_col,
            surgery_date_col=args.surgery_date_col,
            pod_level=False,
            state=state,
        )
    for name, path in args.pod_modality:
        modality = load_table(path, patient_col=args.patient_col)
        audit_modality_role_schema(
            name,
            modality,
            context=f"pod_modality.{name}.schema",
            state=state,
        )
        audit_episode_modality(
            labels,
            modality,
            context=f"pod_modality.{name}",
            patient_col=args.patient_col,
            surgery_date_col=args.surgery_date_col,
            pod_level=True,
            state=state,
        )

    if state.blockers == 0:
        if args.fold_map.exists():
            fold_map = pd.read_pickle(args.fold_map)
            validate_patient_fold_map(
                split_labels,
                fold_map,
                n_outer_splits=args.outer_folds,
                n_inner_splits=args.inner_folds,
                seed=args.seed,
                stratify_columns=[args.surgery_type_col, args.label_col],
                context="fold_map.reuse",
            )
        else:
            fold_map = build_nested_patient_fold_map(
                split_labels,
                stratify_columns=[args.surgery_type_col, args.label_col],
                n_outer_splits=args.outer_folds,
                n_inner_splits=args.inner_folds,
                seed=args.seed,
                context="fold_map.create",
            )
            args.fold_map.parent.mkdir(parents=True, exist_ok=True)
            fold_map.to_pickle(args.fold_map)
        emit("fold_map", patients=len(fold_map), blockers=0)
        labels_with_folds = split_labels.merge(
            fold_map,
            on="patient_id",
            how="left",
            validate="many_to_one",
        )
        print_fold_outcome_summary(
            labels_with_folds,
            label_col=args.label_col,
            fold_col="outer_fold",
            context="fold_map.outer",
        )
        single_class_outer_folds = int(
            labels_with_folds.groupby("outer_fold")[args.label_col].nunique().lt(2).sum()
        )
        single_class_inner_folds = 0
        for outer_fold in range(args.outer_folds):
            development = labels_with_folds.loc[
                labels_with_folds["outer_fold"].ne(outer_fold)
            ]
            inner_column = f"inner_fold_outer_{outer_fold}"
            single_class_inner_folds += int(
                development.groupby(inner_column)[args.label_col].nunique().lt(2).sum()
            )
        emit(
            "fold_map.class_support",
            single_class_outer_folds=single_class_outer_folds,
            single_class_inner_folds=single_class_inner_folds,
        )
        state.block(single_class_outer_folds + single_class_inner_folds)

    emit("audit_summary", blockers=state.blockers)
    return 2 if state.blockers else 0


if __name__ == "__main__":
    sys.exit(main())
