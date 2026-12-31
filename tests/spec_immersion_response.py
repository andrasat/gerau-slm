"""L2: no counterexample to the margin decomposition under order swaps."""
from pathlib import Path
import sys

from hypothesis import given, strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from immersion_response import response  # noqa: E402
sys.path.pop(0)


@given(st.integers(-50, 50), st.integers(-50, 50), st.booleans(), st.booleans())
def test_direction_and_midpoint(d, m, reverse_prompts, reverse_answers):
    row = dict(id="p", language="en", domain="time", alternatives=["first", "last"],
               expected=[0, 1])
    scores = [[m + d - 101, -101], [m - d - 101, -101]]
    if reverse_prompts:
        scores.reverse()
        row["expected"].reverse()
    if reverse_answers:
        row["alternatives"].reverse()
        row["expected"].reverse()
        scores = [s[::-1] for s in scores]
    outcome = ("tie" if abs(m) == abs(d) else "same" if abs(m) > abs(d)
               else "correct" if d > 0 else "backwards")
    assert response(row, dict(id="p", scores=scores)) == (d, m, outcome)
