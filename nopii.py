import re
from transformers import pipeline

detector = pipeline(
    "token-classification",
    model="openai/privacy-filter",
    aggregation_strategy="simple",
)

_org_detector = None


def get_org_detector():
    global _org_detector
    if _org_detector is None:
        _org_detector = pipeline(
            "token-classification",
            model="dslim/bert-base-NER",
            aggregation_strategy="simple",
        )
    return _org_detector


def snap_to_word_boundaries(text, start, end):
    """
    Expand [start, end) outward so it covers complete words.
    Handles camelCase/PascalCase compounds (e.g. 'Citi' inside 'CitiPark')
    by extending to the next whitespace or punctuation boundary.
    """
    while start > 0 and not text[start - 1].isspace() and text[start - 1] not in ".,;:!?()[]{}\"'":
        start -= 1
    while end < len(text) and not text[end].isspace() and text[end] not in ".,;:!?()[]{}\"'":
        end += 1
    return start, end


# Tech abbreviations, common words, and address terms that NER falsely tags as ORG
_ORG_BLOCKLIST = {
    # Tech
    "ui", "uis", "ux", "api", "apis", "sdk", "sdks", "cli", "gui", "poc",
    "css", "html", "sql", "nosql", "devops", "ci", "cd", "ide", "npm",
    "git", "pr", "prs", "seo", "cms", "crm", "erp", "saas", "paas", "iaas",
    # Common false positives
    "l2", "l2+", "e.g", "etc", "the", "a",
    # Address words that get tagged as ORG
    "harbor", "plaza", "avenue", "street", "drive", "lane", "road", "court",
    "boulevard", "way", "place", "suite", "floor", "building", "tower",
    "north", "south", "east", "west", "central",
}

# Non-name words the privacy-filter model sometimes tags as persons
_PERSON_BLOCKLIST = {
    "temp", "pass", "test", "admin", "user", "login", "null", "none",
    "true", "false", "new", "old", "dev", "prod", "stage",
}


def is_false_positive_org(name):
    lower = name.lower().strip()
    if lower in _ORG_BLOCKLIST:
        return True
    # Single character or empty
    if len(lower) <= 1:
        return True
    # Contains digits — likely an account/reference number, not a company name
    if re.search(r'\d', name):
        return True
    return False


def is_false_positive_person(name):
    lower = name.lower().strip()
    if lower in _PERSON_BLOCKLIST:
        return True
    # Contains digits — likely a username, ID, or token, not a person name
    if re.search(r'\d', name):
        return True
    # All lowercase and more than 1 char — not a proper name
    if name == lower and len(name) > 1:
        return True
    return False


def company_label(index):
    return f"Company {index + 1}"


def redact_orgs(text, person_names=None):
    """
    Second-pass redaction using a generic NER model.
    Replaces ORG entities with stable aliases (Company 1, Company 2, …).
    person_names: set of lowercased name tokens already detected as persons,
                  used to avoid misclassifying names like "Dana" as companies.
    Returns (redacted_text, org_alias_map).
    """
    person_names = person_names or set()
    org_detector = get_org_detector()
    raw_entities = org_detector(text)
    entities = merge_entities(
        [e for e in raw_entities if e["entity_group"] == "ORG"]
    )

    def _is_known_person(name):
        parts = name.lower().split()
        return any(p in person_names for p in parts)

    # Build alias map from original text spans (forward order = stable numbering)
    org_alias_map = {}
    for entity in sorted(entities, key=lambda e: e["start"]):
        start, end = snap_to_word_boundaries(text, entity["start"], entity["end"])
        original = text[start:end].strip()
        if is_false_positive_org(original) or _is_known_person(original):
            continue
        key = original.lower()
        if key not in org_alias_map:
            org_alias_map[key] = company_label(len(org_alias_map))

    redacted = text

    for entity in sorted(entities, key=lambda e: e["start"], reverse=True):
        start, end = snap_to_word_boundaries(text, entity["start"], entity["end"])
        original = text[start:end].strip()
        if is_false_positive_org(original) or _is_known_person(original):
            continue
        replacement = org_alias_map.get(original.lower(), "Company ?")

        before = redacted[:start]
        after = redacted[end:]

        needs_space_before = (
            before
            and not before[-1].isspace()
            and before[-1] not in "([{/\"'"
        )
        needs_space_after = (
            after
            and not after[0].isspace()
            and after[0] not in ".,;:!?)]}/\"'"
        )

        if needs_space_before:
            replacement = " " + replacement
        if needs_space_after:
            replacement = replacement + " "

        redacted = before + replacement + after

    # Build display map: { "CitiPark AI": "Company 1" }
    display_map = {}
    for entity in sorted(entities, key=lambda e: e["start"]):
        start, end = snap_to_word_boundaries(text, entity["start"], entity["end"])
        original = text[start:end].strip()
        label = org_alias_map.get(original.lower())
        if original not in display_map and label:
            display_map[original] = label

    # Full-text sweep: replace any remaining occurrences the NER missed,
    # matching longest names first to avoid partial matches.
    # Mask email addresses first so org names inside them aren't partially replaced
    # (e.g. "aurora.support@..." must not become "Company 4.support@...").
    _EMAIL_RE = re.compile(r'[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}')
    email_placeholders = {}
    def _mask_email(m):
        token = f"\x00EMAIL{len(email_placeholders)}\x00"
        email_placeholders[token] = m.group(0)
        return token

    redacted = _EMAIL_RE.sub(_mask_email, redacted)

    for original, label in sorted(display_map.items(), key=lambda x: -len(x[0])):
        redacted = re.sub(re.escape(original), label, redacted, flags=re.IGNORECASE)

    # Restore masked emails so the privacy-filter pass can redact them properly
    for token, original_email in email_placeholders.items():
        redacted = redacted.replace(token, original_email)

    return redacted, display_map


def merge_entities(entities, max_gap=1):
    if not entities:
        return []

    entities = sorted(entities, key=lambda e: e["start"])
    merged = []

    for entity in entities:
        entity = entity.copy()

        if not merged:
            merged.append(entity)
            continue

        previous = merged[-1]

        same_label = entity["entity_group"] == previous["entity_group"]
        close_enough = entity["start"] <= previous["end"] + max_gap

        if same_label and close_enough:
            previous["end"] = max(previous["end"], entity["end"])
            previous["score"] = min(
                float(previous.get("score", 1)),
                float(entity.get("score", 1)),
            )
        else:
            merged.append(entity)

    return merged


def normalise_name(name):
    return " ".join(name.strip().lower().split())


def person_label(index):
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    if index < len(alphabet):
        return f"Person {alphabet[index]}"

    return f"Person {index + 1}"


def build_person_alias_map(text, entities):
    """
    Builds a stable mapping:
      "Andy Fitch" -> "Person A"
      "Andy"       -> "Person A"
      "Fitch"      -> "Person A"
    when a full name is seen.

    This is heuristic, not true coreference resolution.
    """
    person_entities = [
        e for e in entities
        if e["entity_group"] == "private_person"
    ]

    full_names = []
    single_names = []

    for entity in person_entities:
        name = text[entity["start"]:entity["end"]].strip()
        parts = name.split()

        if len(parts) >= 2:
            full_names.append(name)
        elif len(parts) == 1:
            single_names.append(name)

    alias_to_label = {}
    label_index = 0

    # Assign labels to full names first
    for name in full_names:
        canonical = normalise_name(name)

        if canonical in alias_to_label:
            continue

        label = person_label(label_index)
        label_index += 1

        alias_to_label[canonical] = label

        parts = name.split()
        for part in parts:
            part_key = normalise_name(part)

            if part_key not in alias_to_label:
                alias_to_label[part_key] = label

    # Assign labels to remaining single names
    for name in single_names:
        canonical = normalise_name(name)

        if canonical in alias_to_label:
            continue

        alias_to_label[canonical] = person_label(label_index)
        label_index += 1

    return alias_to_label


_NO_SPACE_BEFORE = set("([{/\"'\u2018\u2019")
_NO_SPACE_AFTER  = set(".,;:!?)]}/\"'\u2018\u2019")


def redact_with_pseudonyms(text, entities):
    entities = merge_entities(entities)

    # Split persons into real names vs credential-like tokens
    real_person_entities = [
        e for e in entities
        if e["entity_group"] != "private_person"
        or not is_false_positive_person(text[e["start"]:e["end"]].strip())
    ]

    # Credential entities: detected as private_person but clearly not a name.
    # Snap to full word boundaries so "Temp" inside "TempPass-8841" becomes
    # the whole token, then keep it only if the full token contains digits.
    seen_credential_spans = set()
    credential_entities = []
    for e in entities:
        if e["entity_group"] != "private_person":
            continue
        if not is_false_positive_person(text[e["start"]:e["end"]].strip()):
            continue
        snapped_start, snapped_end = snap_to_word_boundaries(text, e["start"], e["end"])
        token = text[snapped_start:snapped_end]
        if re.search(r'\d', token) and (snapped_start, snapped_end) not in seen_credential_spans:
            seen_credential_spans.add((snapped_start, snapped_end))
            credential_entities.append({
                **e,
                "start": snapped_start,
                "end": snapped_end,
            })

    person_alias_map = build_person_alias_map(text, real_person_entities)

    redacted = text

    all_entities = sorted(
        real_person_entities + credential_entities,
        key=lambda e: e["start"],
        reverse=True,
    )

    for entity in all_entities:
        start = entity["start"]
        end = entity["end"]
        entity_type = entity["entity_group"]
        original = text[start:end].strip()

        if entity_type == "private_person":
            # Credential tokens (snapped, digit-containing) get [username]
            if entity in credential_entities:
                replacement = "[username]"
            elif re.search(r'\d', original) and is_false_positive_person(original):
                replacement = "[username]"
            else:
                replacement = person_alias_map.get(
                    normalise_name(original),
                    "[private_person]",
                )
        else:
            replacement = f"[{entity_type}]"

        before = redacted[:start]
        after = redacted[end:]

        if before and not before[-1].isspace() and before[-1] not in _NO_SPACE_BEFORE:
            replacement = " " + replacement

        if after and not after[0].isspace() and after[0] not in _NO_SPACE_AFTER:
            replacement = replacement + " "

        redacted = before + replacement + after

    # Full-text sweep: catch any occurrences the model missed in long texts.
    # Match longest names first to avoid replacing a first name before a full name.
    for canonical, label in sorted(person_alias_map.items(), key=lambda x: -len(x[0])):
        redacted = re.sub(
            r'\b' + re.escape(canonical) + r'\b',
            label,
            redacted,
            flags=re.IGNORECASE,
        )

    return redacted, person_alias_map


_ALREADY_REDACTED = re.compile(
    r'^\[.+\]$'         # [private_phone], [account_number], etc.
    r'|^Person\b'       # Person A, Person B, Person 27, or bare "Person"
    r'|^Company\b',     # Company 1, Company 2, or bare "Company"
    re.IGNORECASE,
)


def find_suggestions(redacted_text):
    """
    Scan the already-redacted output for potential PII the models missed.
    Uses dslim/bert-base-NER to find PER, ORG, and LOC entities that
    survived redaction and aren't already-replaced aliases.
    Returns a list of { text, hint } dicts (hint = 'person'|'company'|'location').
    """
    org_detector = get_org_detector()
    raw = org_detector(redacted_text)
    merged = merge_entities(raw)

    seen = set()
    suggestions = []

    hint_map = {"PER": "person", "ORG": "company", "LOC": "location"}

    for entity in merged:
        group = entity["entity_group"]
        if group not in hint_map:
            continue

        word = redacted_text[entity["start"]:entity["end"]].strip()

        if not word or word.lower() in seen:
            continue
        if _ALREADY_REDACTED.match(word):
            continue
        if group == "ORG" and is_false_positive_org(word):
            continue
        if group == "PER" and is_false_positive_person(word):
            continue

        seen.add(word.lower())
        suggestions.append({"text": word, "hint": hint_map[group]})

    return suggestions


if __name__ == "__main__":
    text = """
Andy Fitch emailed Sarah Jones at sarah@example.com.
Later, Andy called Sarah on +44 7700 900123.
Fitch then sent the notes to Bob.
"""

    raw_entities = detector(text)
    entities = merge_entities(raw_entities)

    redacted_text, person_map = redact_with_pseudonyms(text, entities)

    print("Redacted text:")
    print(redacted_text)

    print("\nPerson map:")
    for original, replacement in person_map.items():
        print(f"{original} -> {replacement}")