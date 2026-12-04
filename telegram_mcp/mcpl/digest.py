"""MCPL RFC-003 §3.1 / SPEC §17.2 canonical manifest digest.

Implements the normative manifest digest algorithm in pure Python stdlib:

    revision = "sha256:" + base64url_unpadded(SHA-256(JCS(normalize(manifest_without_revision))))

Conforms to the official vectors in `mcpl/conformance/manifest-digest-vectors.json`:
- Strips ONLY the root `revision` member (never nested `revision` fields).
- Enforces the identifier charset `[A-Za-z0-9._:*-]+` at identifier positions
  (capability path segments recursively, featureSet names, set-valued arrays of
  all strings, tagOntology keys/facets/values/treatment tags).
- Normalizes set-valued arrays (`featureSets.*.uses`,
  `featureSets.*.tagOntology.coreTags`, `featureSets.*.tagOntology.tags.*.implies`)
  by UTF-8 byte order ascending with deduplication ONLY when `featureSets` is a
  mapping and the array contains only strings (SPEC §17.2 totality).
- Preserves all list-valued arrays verbatim (`keyed.*.values`,
  `suggestedTreatment`, and `tagsAny`/`tagsAll`/`tagsNone` inside rules).
- Serializes with RFC 8785 JSON Canonicalization Scheme (UTF-16 code-unit
  object key sorting, ECMAScript string escaping, ECMA-262 §7.1.12.1 number
  formatting).
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

_IDENT_RE = re.compile(r"^[A-Za-z0-9._:*-]+$")
_NON_CAPABILITY_ROOT_KEYS = frozenset({"version", "revision", "featureSets"})


class ManifestDigestError(ValueError):
    """Raised when a manifest violates a fail-closed digest precondition."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ManifestDigestResult:
    """Breakdown of a canonical manifest digest computation."""

    canonical_json: str
    sha256_hex: str
    digest: str


def sort_utf8_set(values: Iterable[str]) -> list[str]:
    """Deduplicate and sort strings by ascending UTF-8 byte sequence."""
    return sorted(set(values), key=lambda s: s.encode("utf-8"))


def _check_ident(value: str, path: str) -> None:
    if not _IDENT_RE.match(value):
        raise ManifestDigestError(
            "identifier_charset",
            f"{path} = {value!r} does not match [A-Za-z0-9._:*-]+",
        )


def _check_capability_tree(value: Any, path: str) -> None:
    """Recursively validate every nested object key under a capability root."""
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ManifestDigestError(
                    "identifier_charset",
                    f"{path}.{k!r} is not a string identifier",
                )
            child_path = f"{path}.{k}" if path else k
            _check_ident(k, child_path)
            _check_capability_tree(v, child_path)


def _normalize_string_set(value: Any, path: str) -> Any:
    """Apply set semantics iff `value` is a list whose elements are all strings."""
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        for item in value:
            _check_ident(item, f"{path}[]")
        return sort_utf8_set(value)
    return value


def _check_string_list_idents(value: Any, path: str) -> None:
    """Validate string identifiers in a list-valued array without reordering."""
    if isinstance(value, list):
        for item in value:
            if isinstance(item, str):
                _check_ident(item, f"{path}[]")


def _normalize_tag_ontology(ontology: Any, base_path: str) -> Any:
    if not isinstance(ontology, dict):
        return ontology

    out: dict[str, Any] = dict(ontology)

    if "coreTags" in out:
        out["coreTags"] = _normalize_string_set(out["coreTags"], f"{base_path}.coreTags")

    tags = out.get("tags")
    if isinstance(tags, dict):
        norm_tags: dict[str, Any] = {}
        for tag_name, tag_def in tags.items():
            tag_path = f"{base_path}.tags.{tag_name}"
            if isinstance(tag_name, str):
                _check_ident(tag_name, tag_path)
            if isinstance(tag_def, dict):
                norm_def = dict(tag_def)
                if isinstance(norm_def.get("facet"), str):
                    _check_ident(norm_def["facet"], f"{tag_path}.facet")
                if "implies" in norm_def:
                    norm_def["implies"] = _normalize_string_set(
                        norm_def["implies"], f"{tag_path}.implies"
                    )
                norm_tags[tag_name] = norm_def
            else:
                norm_tags[tag_name] = tag_def
        out["tags"] = norm_tags

    keyed = out.get("keyed")
    if isinstance(keyed, dict):
        for key_name, key_def in keyed.items():
            key_path = f"{base_path}.keyed.{key_name}"
            if isinstance(key_name, str):
                _check_ident(key_name, key_path)
            if isinstance(key_def, dict) and "values" in key_def:
                _check_string_list_idents(key_def["values"], f"{key_path}.values")

    suggested = out.get("suggestedTreatment")
    if isinstance(suggested, list):
        for idx, rule in enumerate(suggested):
            if isinstance(rule, dict):
                for field in ("tagsAny", "tagsAll", "tagsNone"):
                    if field in rule:
                        _check_string_list_idents(
                            rule[field], f"{base_path}.suggestedTreatment[{idx}].{field}"
                        )

    return out


def _normalize_feature_sets(feature_sets: Any) -> Any:
    # SPEC §17.2 totality: non-object featureSets (e.g. legacy array shape) are
    # hashed verbatim with no set normalization and no identifier validation.
    if not isinstance(feature_sets, dict):
        return feature_sets

    out: dict[str, Any] = {}
    for fs_name, fs_def in feature_sets.items():
        fs_path = f"featureSets.{fs_name}"
        if isinstance(fs_name, str):
            _check_ident(fs_name, fs_path)
        if isinstance(fs_def, dict):
            norm_fs = dict(fs_def)
            if "uses" in norm_fs:
                norm_fs["uses"] = _normalize_string_set(norm_fs["uses"], f"{fs_path}.uses")
            if "tagOntology" in norm_fs:
                norm_fs["tagOntology"] = _normalize_tag_ontology(
                    norm_fs["tagOntology"], f"{fs_path}.tagOntology"
                )
            out[fs_name] = norm_fs
        else:
            out[fs_name] = fs_def
    return out


def _jcs_number(value: int | float) -> str:
    """Format a finite JSON number per RFC 8785 §3.2.2.3 (ECMA-262 §7.1.12.1)."""
    if isinstance(value, int) and not isinstance(value, bool):
        if -10**21 < value < 10**21:
            return str(value)
        value = float(value)

    if not math.isfinite(value):
        raise ManifestDigestError(
            "non_finite_number",
            f"Non-finite number {value!r} cannot be canonicalized in JCS",
        )
    if value == 0.0:
        return "0"

    sign = "-" if value < 0 else ""
    abs_val = abs(value)
    # CPython's repr(float) uses David Gay's shortest round-tripping dtoa,
    # matching IEEE 754 / ECMAScript Number::toString digit selection.
    raw = repr(abs_val)
    if "e" in raw or "E" in raw:
        mantissa, exp_part = re.split(r"[eE]", raw, maxsplit=1)
        exp = int(exp_part)
    else:
        mantissa = raw
        exp = 0

    if "." in mantissa:
        int_part, frac_part = mantissa.split(".", 1)
        digits = int_part + frac_part
        # n_exp is the decimal point position relative to the first nonzero digit
        # (value = 0.<digits> * 10**n_exp).
        n_exp = len(int_part) + exp
    else:
        digits = mantissa
        n_exp = len(mantissa) + exp

    # Strip leading zeros (adjusting n_exp) and trailing zeros.
    stripped_leading = digits.lstrip("0")
    leading_zeros = len(digits) - len(stripped_leading)
    n_exp -= leading_zeros
    digits = stripped_leading.rstrip("0")
    k = len(digits)

    if k <= n_exp <= 21:
        return sign + digits + ("0" * (n_exp - k))
    if 0 < n_exp <= 21:
        return sign + digits[:n_exp] + "." + digits[n_exp:]
    if -6 < n_exp <= 0:
        return sign + "0." + ("0" * (-n_exp)) + digits

    e = n_exp - 1
    exp_str = f"e+{e}" if e >= 0 else f"e{e}"
    if k == 1:
        return sign + digits + exp_str
    return sign + digits[0] + "." + digits[1:] + exp_str


def jcs_canonicalize(value: Any) -> str:
    """Serialize any JSON-compatible Python value according to RFC 8785 (JCS)."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _jcs_number(value)
    if isinstance(value, str):
        # Python's json.dumps with ensure_ascii=False escapes ONLY `"`, `\`,
        # `\b`, `\f`, `\n`, `\r`, `\t`, and C0 controls (\u00xx lowercase),
        # preserving U+007F, U+2028/U+2029, combining marks, and UTF-8 verbatim.
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(jcs_canonicalize(item) for item in value) + "]"
    if isinstance(value, dict):
        # RFC 8785 §3.2.3: sort object keys by UTF-16 code-unit order.
        sorted_keys = sorted(value.keys(), key=lambda k: k.encode("utf-16-be"))
        members = [
            f"{jcs_canonicalize(k)}:{jcs_canonicalize(value[k])}" for k in sorted_keys
        ]
        return "{" + ",".join(members) + "}"
    raise TypeError(f"Value of type {type(value).__name__} is not JSON-canonicalizable")


def canonicalize_manifest(manifest: Any) -> str:
    """Strip root `revision`, validate identifiers, normalize sets, and JCS-encode."""
    if not isinstance(manifest, dict):
        raise ManifestDigestError(
            "manifest_not_object",
            f"Manifest must be a JSON object, got {type(manifest).__name__}",
        )

    normalized: dict[str, Any] = {}
    for key, val in manifest.items():
        if key == "revision":
            # Strip ONLY at the manifest root.
            continue
        if key == "featureSets":
            normalized[key] = _normalize_feature_sets(val)
        elif key == "version":
            normalized[key] = val
        else:
            if not isinstance(key, str):
                raise ManifestDigestError(
                    "identifier_charset",
                    f"Root capability key {key!r} is not a string",
                )
            _check_ident(key, key)
            _check_capability_tree(val, key)
            normalized[key] = val

    return jcs_canonicalize(normalized)


def compute_manifest_digest_details(manifest: Any) -> ManifestDigestResult:
    """Compute canonical JSON, SHA-256 hex, and `sha256:<base64url>` digest."""
    canonical = canonicalize_manifest(manifest)
    raw_hash = hashlib.sha256(canonical.encode("utf-8")).digest()
    sha256_hex = raw_hash.hex()
    b64url = base64.urlsafe_b64encode(raw_hash).rstrip(b"=").decode("ascii")
    return ManifestDigestResult(
        canonical_json=canonical,
        sha256_hex=sha256_hex,
        digest=f"sha256:{b64url}",
    )


def compute_manifest_digest(manifest: Any) -> str:
    """Return the RFC-003 §3.1 manifest revision string (`sha256:<base64url>`)."""
    return compute_manifest_digest_details(manifest).digest
