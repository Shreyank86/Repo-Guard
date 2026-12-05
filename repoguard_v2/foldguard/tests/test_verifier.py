from pathlib import Path

import pytest

from foldguard.index import build
from foldguard.verifier import quote_in_text, verify

SAMPLE = Path(__file__).resolve().parents[1] / "eval" / "sample_folder"


@pytest.fixture(scope="module")
def index():
    return build(SAMPLE)


def test_quote_in_text_whitespace_normalised():
    assert quote_in_text("annual  plot\nfee is $35", "The annual plot fee is $35, payable")
    assert not quote_in_text("annual plot fee is $36", "The annual plot fee is $35, payable")
    assert not quote_in_text("   ", "anything")
    assert not quote_in_text("Annual plot fee", "The annual plot fee")  # case-sensitive


@pytest.mark.parametrize("file,quote", [
    ("handbook.txt", "The annual plot fee is $35, payable by March 1."),
    ("meeting_notes.md", "held on Saturday 18 October"),
    ("annual_report.pdf", "We donated 310 kilograms of vegetables to the Eastside Food Bank."),
    ("volunteer_schedule.docx", "Lucia Ferreira coordinates the compost team."),
    ("watering.py", "return BASE_MINUTES + 15"),
])
def test_verbatim_quotes_verified_in_every_format(index, file, quote):
    assert verify({"quote": quote, "file": file}, SAMPLE, index) == (True, f"quote found in {file}")


def test_rejections(index):
    assert not verify({"quote": "The annual plot fee is $35", "file": "meeting_notes.md"}, SAMPLE, index)[0]  # wrong file
    assert not verify({"quote": "The annual plot fee is $50", "file": "handbook.txt"}, SAMPLE, index)[0]  # altered
    assert not verify({"quote": "The annual plot fee is $35", "file": "missing.txt"}, SAMPLE, index)[0]
    assert not verify({"file": "handbook.txt"}, SAMPLE, index)[0]
    assert not verify({"quote": "x", "file": None}, SAMPLE, index)[0]


def test_python_claims_use_ast_verifier(index):
    ok = {"quote": "def watering_minutes(temperature_c, rained_today=False):", "file": "watering.py"}
    assert verify({**ok, "type": "has_parameter", "symbol": "watering_minutes", "parameter": "rained_today"},
                  SAMPLE, index)[0]
    bad, reason = verify({**ok, "type": "has_parameter", "symbol": "watering_minutes", "parameter": "humidity"},
                         SAMPLE, index)
    assert not bad and reason.startswith("AST verifier: REFUTED")
