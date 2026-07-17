"""Unit tests for the mock NER heuristic recognizer."""

from redaction_mcp.redaction.ner import MockNERPipeline


def test_labeled_applicant_name_detected():
    ner = MockNERPipeline()
    spans = ner.detect("Applicant Name: Jonathan A. Whitfield\nOther text.")
    names = [s for s in spans if s.entity_type.value == "PERSON_NAME"]
    assert any("Whitfield" in s.raw_value for s in names)
    assert all(s.confidence >= 0.9 for s in names)


def test_honorific_name_detected_at_lower_confidence():
    ner = MockNERPipeline()
    spans = ner.detect("Dr. Susan Ferreira reviewed the file.")
    names = [s for s in spans if s.entity_type.value == "PERSON_NAME"]
    assert len(names) == 1
    assert names[0].raw_value == "Susan Ferreira"
    assert names[0].confidence < 0.9


def test_labeled_address_detected():
    ner = MockNERPipeline()
    spans = ner.detect("Mailing Address: 4820 Elm Street, Springfield, IL 62704\n")
    addresses = [s for s in spans if s.entity_type.value == "ADDRESS"]
    assert len(addresses) == 1
    assert "Springfield" in addresses[0].raw_value


def test_unlabeled_full_address_still_detected_at_lower_confidence():
    ner = MockNERPipeline()
    text = "Please forward correspondence to 200 Park Avenue, New York, NY 10166 promptly."
    spans = ner.detect(text)
    addresses = [s for s in spans if s.entity_type.value == "ADDRESS"]
    assert len(addresses) == 1
    assert addresses[0].confidence < 0.9
