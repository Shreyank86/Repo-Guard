from pathlib import Path

import pytest

from foldguard.index import build
from foldguard.verifier import is_relevant, quote_in_text, verify

SAMPLE = Path(__file__).resolve().parents[1] / "eval" / "sample_folder"


@pytest.fixture(scope="module")
def index():
    return build(SAMPLE)


def test_quote_in_text_whitespace_normalised():
    assert quote_in_text("annual  plot\nfee is $35", "The annual plot fee is $35, payable")
    assert not quote_in_text("annual plot fee is $36", "The annual plot fee is $35, payable")
    assert not quote_in_text("   ", "anything")
    assert not quote_in_text("Annual plot fee", "The annual plot fee")  # case-sensitive


@pytest.mark.parametrize("file,quote,question,answer", [
    ("handbook.txt", "The annual plot fee is $35, payable by March 1.", "How much is the annual plot fee?", "$35"),
    ("meeting_notes.md", "held on Saturday 18 October", "When is the harvest festival held?", "Saturday 18 October"),
    ("annual_report.pdf", "We donated 310 kilograms of vegetables to the Eastside Food Bank.",
     "Which food bank received donated vegetables?", "Eastside Food Bank"),
    ("volunteer_schedule.docx", "Lucia Ferreira coordinates the compost team.",
     "Who coordinates the compost team?", "Lucia Ferreira"),
    ("watering.py", "return BASE_MINUTES + 15", "How many watering minutes on hot days?", "BASE_MINUTES + 15"),
])
def test_verbatim_relevant_quotes_verified_in_every_format(index, file, quote, question, answer):
    assert verify({"quote": quote, "file": file}, SAMPLE, index, question, answer) == ("VERIFIED", f"quote found in {file}")


def test_rejections(index):
    q, a = "How much is the annual plot fee?", "$35"
    assert verify({"quote": "The annual plot fee is $35", "file": "meeting_notes.md"}, SAMPLE, index, q, a)[0] == "NOT_FOUND"
    assert verify({"quote": "The annual plot fee is $50", "file": "handbook.txt"}, SAMPLE, index, q, a)[0] == "NOT_FOUND"
    assert verify({"quote": "The annual plot fee is $35", "file": "missing.txt"}, SAMPLE, index, q, a)[0] == "NOT_FOUND"
    assert verify({"file": "handbook.txt"}, SAMPLE, index, q, a)[0] == "MALFORMED"
    assert verify({"quote": "x", "file": None}, SAMPLE, index, q, a)[0] == "MALFORMED"


WATERING_Q = "How many minutes of watering does a bed get when the temperature is 30 degrees or more?"


def test_watering_case_unrelated_real_quote_is_unsupported(index):
    """Regression: the model answered "35" citing the real watering code AND the real, unrelated
    plot-fee sentence (it also contains "35"). Before the relevance check both were VERIFIED."""
    code = {"statement": "At 30 degrees or more a bed gets BASE_MINUTES + 15 minutes of watering",
            "quote": "if temperature_c >= 30:\n    return BASE_MINUTES + 15\n", "file": "watering.py"}
    fee = {"statement": "The answer is 35", "quote": "The annual plot fee is $35, payable by March 1.\n",
           "file": "handbook.txt"}
    assert verify(code, SAMPLE, index, WATERING_Q, "35")[0] == "VERIFIED"
    status, reason = verify(fee, SAMPLE, index, WATERING_Q, "35")
    assert status == "UNSUPPORTED" and "question" in reason


def test_quote_must_share_content_with_claim(index):
    # relevant to the question (watering/minutes) but not to what the claim states
    claim = {"statement": "Mara Okafor coordinates plots", "quote": "BASE_MINUTES = 20", "file": "watering.py"}
    assert verify(claim, SAMPLE, index, WATERING_Q, "35") == ("UNSUPPORTED", "quote shares no content word with the claim")
    # without a statement the answer is used
    assert verify({"quote": "BASE_MINUTES = 20", "file": "watering.py"}, SAMPLE, index, WATERING_Q, "20 minutes")[0] == "VERIFIED"


def test_is_relevant_ignores_filler_and_matches_numbers_and_stems():
    assert is_relevant("members harvested 1,180 kilograms", "How much did members harvest?", "1,180 kg")[0]
    assert not is_relevant("How many does it have", "How many does it have?", "many")[0]


def test_python_claims_use_ast_verifier(index):
    ok = {"quote": "def watering_minutes(temperature_c, rained_today=False):", "file": "watering.py"}
    q, a = "Which parameters does watering_minutes take?", "temperature_c and rained_today"
    assert verify({**ok, "type": "has_parameter", "symbol": "watering_minutes", "parameter": "rained_today"},
                  SAMPLE, index, q, a)[0] == "VERIFIED"
    status, reason = verify({**ok, "type": "has_parameter", "symbol": "watering_minutes", "parameter": "humidity"},
                            SAMPLE, index, q, a)
    assert status == "REFUTED" and reason.startswith("AST verifier: REFUTED")
