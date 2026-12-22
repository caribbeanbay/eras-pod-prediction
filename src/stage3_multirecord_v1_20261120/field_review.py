"""서버 내부 서식 목록을 종류별 필드 선택표와 정확한 서식별 승인본으로 변환한다."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from catalog import (CATEGORIES, SCHEMA, classify_exact_form, is_patient_key_field, parse_allowlist, unique_json_keys,
                     write_private_new)

def field_menu(review, digest):
    parse_allowlist(review, allow_empty=True)
    options = {family: set() for family in CATEGORIES}
    for row in review["forms"]:
        family = classify_exact_form(row["form_code"], row["form_name"], row["form_type"])
        if family:
            options[family].update(field for field in row["available_fields"] if not is_patient_key_field(field))
    return {"review_sha256": digest, "categories": {
        family: {"available_fields": sorted(fields), "selected_fields": []}
        for family, fields in options.items()}}


def finalize(review, digest, selection):
    menu = field_menu(review, digest)
    if (not isinstance(selection, dict) or selection.get("review_sha256") != digest
            or set(selection.get("categories", {})) != set(CATEGORIES)):
        raise ValueError("SELECTION_SOURCE_CHANGED")
    chosen = {}
    for family in CATEGORIES:
        row = selection["categories"][family]
        fields = row["selected_fields"]
        options = menu["categories"][family]["available_fields"]
        if (row["available_fields"] != options or not isinstance(fields, list)
                or any(not isinstance(field, str) or field not in options for field in fields)
                or len(set(fields)) != len(fields)):
            raise ValueError("INVALID_FAMILY_SELECTION")
        chosen[family] = fields
    # 원래 JSON의 형식이나 암시적 suggested_category를 승인으로 취급하지 않는다.
    output = {"schema": SCHEMA, "status": "FINAL_CATEGORY_FIELDS_V1", "review_sha256": digest,
              "forms": []}
    for row in review["forms"]:
        family = classify_exact_form(row["form_code"], row["form_name"], row["form_type"])
        if family is None:
            continue
        available = set(row["available_fields"])
        fields = [field for field in chosen[family] if field in available]
        if fields:
            entry = {key: row[key] for key in
                     ("form_code", "form_name", "form_type", "available_fields")}
            output["forms"].append(dict(entry, category=family, fields=fields))
    parse_allowlist(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fields", "approve"])
    parser.add_argument("--review", required=True, type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if (args.mode == "approve") != bool(args.selection):
        parser.error("--selection is required for approve only")
    try:
        raw = args.review.read_bytes()
        review = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_json_keys)
        digest = sha256(raw).hexdigest()
        if args.mode == "fields":
            output = field_menu(review, digest)
        else:
            selection = json.loads(args.selection.read_text(encoding="utf-8-sig"),
                                   object_pairs_hook=unique_json_keys)
            output = finalize(review, digest, selection)
        write_private_new(args.output, output)
    except (KeyError, OSError, TypeError, ValueError):
        parser.exit(2, "목록·선택 필드·새 출력 경로를 확인하세요.\n")
    print("FIELD_MENU_READY" if args.mode == "fields" else "FINAL_APPROVED")


if __name__ == "__main__":
    main()
