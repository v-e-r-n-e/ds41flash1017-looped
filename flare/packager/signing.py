"""RFC 8032 Ed25519 cryptographic signing & Flare publisher trust tooling.

Pure-Python implementation (no external crypto dependencies required) matching
`NVIDIA/flare-local-inference` publisher key schema:
    [{
        "name": "...",
        "namespace": "...",
        "public_key": [<32 integers 0..255>],
        "development": true
    }]

SECURITY GUARDRAIL: Never commit real Ed25519 private signing keys to git.
Private seeds must be generated and stored outside the repository (e.g. `~/.config/flare/`).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Mapping, Tuple

# ============================================================================
# RFC 8032 Ed25519 (Curve25519 twisted Edwards: -x^2 + y^2 = 1 + d*x^2*y^2)
# ============================================================================

_P = (1 << 255) - 19
_L = (1 << 252) + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)  # sqrt(-1) mod p

_BY = (4 * pow(5, _P - 2, _P)) % _P


def _xrecover(y: int) -> int:
    xx = ((y * y - 1) * pow(_D * y * y + 1, _P - 2, _P)) % _P
    x = pow(xx, (_P + 3) // 8, _P)
    if (x * x - xx) % _P != 0:
        x = (x * _I) % _P
    if x % 2 != 0:
        x = _P - x
    return x


_BX = _xrecover(_BY)
_B = (_BX % _P, _BY % _P, 1, (_BX * _BY) % _P)
_ID = (0, 1, 1, 0)


def _point_add(
    p: Tuple[int, int, int, int],
    q: Tuple[int, int, int, int],
) -> Tuple[int, int, int, int]:
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (2 * t1 * t2 * _D) % _P
    d = (2 * z1 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _scalar_mul(p: Tuple[int, int, int, int], e: int) -> Tuple[int, int, int, int]:
    res = _ID
    addend = p
    while e > 0:
        if e & 1:
            res = _point_add(res, addend)
        addend = _point_add(addend, addend)
        e >>= 1
    return res


def _point_encode(p: Tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = p
    zi = pow(z, _P - 2, _P)
    x = (x * zi) % _P
    y = (y * zi) % _P
    encoded = y | ((x & 1) << 255)
    return encoded.to_bytes(32, "little")


def _point_decode(data: bytes) -> Tuple[int, int, int, int]:
    if len(data) != 32:
        raise ValueError("Ed25519 point encoding must be 32 bytes")
    n = int.from_bytes(data, "little")
    sign = (n >> 255) & 1
    y = n & ((1 << 255) - 1)
    if y >= _P:
        raise ValueError("Non-canonical y coordinate")
    xx = ((y * y - 1) * pow(_D * y * y + 1, _P - 2, _P)) % _P
    x = pow(xx, (_P + 3) // 8, _P)
    if (x * x - xx) % _P != 0:
        x = (x * _I) % _P
        if (x * x - xx) % _P != 0:
            raise ValueError("Point not on Ed25519 curve")
    if x == 0 and sign == 1:
        raise ValueError("Invalid negative zero x coordinate")
    if (x & 1) != sign:
        x = _P - x
    return (x, y, 1, (x * y) % _P)


def _point_equal(p: Tuple[int, int, int, int], q: Tuple[int, int, int, int]) -> bool:
    return (p[0] * q[2] - q[0] * p[2]) % _P == 0 and (p[1] * q[2] - q[1] * p[2]) % _P == 0


def _clamp_seed(seed: bytes) -> Tuple[int, bytes]:
    if len(seed) != 32:
        raise ValueError(f"Ed25519 private seed must be 32 bytes, got {len(seed)}")
    h = hashlib.sha512(seed).digest()
    a_bytes = bytearray(h[:32])
    a_bytes[0] &= 248
    a_bytes[31] &= 63
    a_bytes[31] |= 64
    a = int.from_bytes(a_bytes, "little")
    return a, h[32:]


def generate_keypair() -> Tuple[bytes, bytes]:
    """Generate a fresh random `(private_seed_32b, public_key_32b)` Ed25519 pair."""
    seed = os.urandom(32)
    return seed, public_key_from_seed(seed)


def public_key_from_seed(seed: bytes) -> bytes:
    """Derive 32-byte Ed25519 public key from 32-byte private seed."""
    a, _ = _clamp_seed(seed)
    return _point_encode(_scalar_mul(_B, a))


def ed25519_sign(seed: bytes, message: bytes) -> bytes:
    """Produce a deterministic 64-byte RFC 8032 Ed25519 signature."""
    a, prefix = _clamp_seed(seed)
    pub = _point_encode(_scalar_mul(_B, a))
    r_int = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _L
    r_enc = _point_encode(_scalar_mul(_B, r_int))
    k_int = int.from_bytes(hashlib.sha512(r_enc + pub + message).digest(), "little") % _L
    s_int = (r_int + k_int * a) % _L
    return r_enc + s_int.to_bytes(32, "little")


def ed25519_verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """Verify a 64-byte RFC 8032 Ed25519 signature."""
    if len(public_key) != 32 or len(signature) != 64:
        return False
    r_bytes = signature[:32]
    s_int = int.from_bytes(signature[32:], "little")
    if s_int >= _L:
        return False
    try:
        a_pt = _point_decode(public_key)
        r_pt = _point_decode(r_bytes)
    except ValueError:
        return False
    k_int = int.from_bytes(hashlib.sha512(r_bytes + public_key + message).digest(), "little") % _L
    lhs = _scalar_mul(_B, s_int)
    rhs = _point_add(r_pt, _scalar_mul(a_pt, k_int))
    return _point_equal(lhs, rhs)


# ============================================================================
# Flare Publisher JSON (`flare-publisher-local.json`) & `trust.toml`
# ============================================================================


def build_publisher_profiles(
    name: str,
    namespace: str,
    public_key: bytes,
    development: bool = True,
) -> List[Dict[str, Any]]:
    """Build Flare's `publishers.json` / `flare-publisher-local.json` profile array."""
    if len(public_key) != 32:
        raise ValueError(f"public_key must be 32 bytes, got {len(public_key)}")
    if not name or not namespace:
        raise ValueError("Publisher name and namespace must be non-empty")
    return [
        {
            "name": name,
            "namespace": namespace,
            "public_key": [int(b) for b in public_key],
            "development": bool(development),
        }
    ]


def validate_publisher_profiles(profiles: Any) -> List[Dict[str, Any]]:
    """Validate a parsed `flare-publisher-local.json` object against Flare's exact schema."""
    if not isinstance(profiles, list) or len(profiles) == 0:
        raise ValueError("Publisher keys JSON must be a non-empty JSON array")
    validated = []
    for idx, item in enumerate(profiles):
        if not isinstance(item, Mapping):
            raise ValueError(f"Publisher entry {idx} must be a JSON object")
        for forbidden in ("private_key", "secret_key", "seed", "private_seed"):
            if forbidden in item:
                raise ValueError(
                    f"SECURITY ERROR: forbidden private key field {forbidden!r} in publisher JSON"
                )
        name = item.get("name")
        namespace = item.get("namespace")
        pk = item.get("public_key")
        if not isinstance(name, str) or not name:
            raise ValueError(f"Publisher entry {idx} missing non-empty string 'name'")
        if not isinstance(namespace, str) or not namespace:
            raise ValueError(f"Publisher entry {idx} missing non-empty string 'namespace'")
        if (
            not isinstance(pk, list)
            or len(pk) != 32
            or not all(isinstance(b, int) and not isinstance(b, bool) and 0 <= b <= 255 for b in pk)
        ):
            raise ValueError(
                f"Publisher entry {idx} 'public_key' must be an array of 32 integers in [0, 255]"
            )
        validated.append(
            {
                "name": name,
                "namespace": namespace,
                "public_key": list(pk),
                "development": bool(item.get("development", False)),
            }
        )
    return validated


def write_publisher_keys_json(
    path: Path,
    name: str,
    namespace: str,
    public_key: bytes,
    development: bool = True,
) -> Path:
    profiles = build_publisher_profiles(name, namespace, public_key, development=development)
    validate_publisher_profiles(profiles)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profiles, indent=2) + "\n", encoding="utf-8")
    return path


def write_trust_toml(
    path: Path,
    namespace: str,
    public_key: bytes,
) -> Path:
    """Write a Flare offline `trust.toml` approving `(namespace, public_key)`."""
    if len(public_key) != 32:
        raise ValueError("public_key must be 32 bytes")
    pk_hex = public_key.hex()
    content = (
        "# Flare local trust store (public verification fingerprint only; no private keys)\n"
        f"[publishers.\"{namespace}\"]\n"
        f"approved = true\n"
        f"ed25519_public_key_hex = \"{pk_hex}\"\n"
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def assert_safe_private_key_destination(path: Path, repo_root: Path) -> None:
    """Refuse to write a real private key inside the git repository tree."""
    resolved = Path(path).resolve()
    repo_resolved = Path(repo_root).resolve()
    tmp_resolved = Path(tempfile.gettempdir()).resolve()
    if str(resolved).startswith(str(repo_resolved) + os.sep) and not str(resolved).startswith(
        str(tmp_resolved) + os.sep
    ):
        raise ValueError(
            f"Refusing to write private signing key inside repository tree: {resolved}. "
            "Store private keys outside git (e.g. ~/.config/flare/local-signing.key)."
        )
