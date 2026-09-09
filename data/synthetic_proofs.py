"""Synthetic Lean 4 theorem-proof pair generation for CTM Prover prototyping.

Generates simple but structurally valid Lean 4 theorems with tactic proofs.
Five templates: additive commutativity, reflexivity, transitivity,
additive identity, multiplicative identity.
"""

from typing import List, Optional, Tuple
import random


# ── Template families ──────────────────────────────────────────────────────

TEMPLATES: List[dict] = [
    # ── 1. Additive commutativity ──────────────────────────────────────────
    {
        "name": "add_comm",
        "statement": "theorem add_comm_{suffix} (a b : Nat) : a + b = b + a :=",
        "proof": [
            "induction a with",
            "| zero =>",
            "  simp",
            "| succ a ih =>",
            "  simp [ih]",
        ],
    },
    # ── 2. Reflexivity ─────────────────────────────────────────────────────
    {
        "name": "eq_reflexive",
        "statement": "theorem eq_reflexive_{suffix} (a : Nat) : a = a :=",
        "proof": ["rfl"],
    },
    # ── 3. Transitivity ────────────────────────────────────────────────────
    {
        "name": "eq_transitive",
        "statement": (
            "theorem eq_transitive_{suffix} (a b c : Nat) "
            "(h1 : a = b) (h2 : b = c) : a = c :="
        ),
        "proof": ["rw [h1, h2]"],
    },
    # ── 4. Additive identity ───────────────────────────────────────────────
    {
        "name": "add_zero",
        "statement": "theorem add_zero_{suffix} (a : Nat) : a + 0 = a :=",
        "proof": [
            "induction a with",
            "| zero =>",
            "  rfl",
            "| succ a ih =>",
            "  simp [ih]",
        ],
    },
    # ── 5. Multiplicative identity ─────────────────────────────────────────
    {
        "name": "mul_one",
        "statement": "theorem mul_one_{suffix} (a : Nat) : a * 1 = a :=",
        "proof": [
            "induction a with",
            "| zero =>",
            "  rfl",
            "| succ a ih =>",
            "  simp [ih]",
        ],
    },
]


def _random_suffix(rng: random.Random, length: int = 4) -> str:
    """Generate a random alphanumeric suffix to create unique theorem names."""
    return "".join(rng.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=length))


def generate_simple_theorems(n: int, seed: Optional[int] = None) -> List[Tuple[str, List[str]]]:
    """Generate *n* simple Lean 4 theorem-proof pairs.

    Each pair is ``(theorem_statement, tactic_list)`` where
    *theorem_statement* is a valid Lean 4 ``theorem`` declaration and
    *tactic_list* is a list of tactic strings (lines of the proof block).

    Templates are cycled round-robin to guarantee even coverage across
    all five proof patterns.

    Args:
        n: Number of theorem-proof pairs to generate.
        seed: Random seed for reproducible output. If None, uses global random.
    """
    rng = random.Random(seed) if seed is not None else random
    results: List[Tuple[str, List[str]]] = []
    for i in range(n):
        tmpl = TEMPLATES[i % len(TEMPLATES)]
        suffix = _random_suffix(rng)
        statement = tmpl["statement"].format(suffix=suffix)
        proof = list(tmpl["proof"])  # shallow copy
        results.append((statement, proof))
    return results


def theorems_to_lean_source(
    pairs: List[Tuple[str, List[str]]],
    imports: str = "import Mathlib\n",
) -> str:
    """Format theorem-proof pairs as a single Lean 4 source string.

    Each theorem body is wrapped in ``:= by`` … ``end`` with the tactic
    sequence indented by two spaces.
    """
    lines: List[str] = [imports, ""]
    for statement, tactics in pairs:
        lines.append(statement)
        lines.append("  by")
        for tac in tactics:
            lines.append(f"    {tac}")
        lines.append("")
    return "\n".join(lines)
