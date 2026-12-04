from functools import lru_cache
from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_analyzer.nlp_engine import NlpEngineProvider
from stdnum.in_ import aadhaar

class AadhaarRecognizer(PatternRecognizer):
    def validate_result(self, pattern_text: str) -> bool:
        return aadhaar.is_valid(pattern_text.replace(" ", "").replace("-", ""))

@lru_cache(maxsize=1)
def analyzer() -> AnalyzerEngine:
    engine = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
    }).create_engine()
    result = AnalyzerEngine(nlp_engine=engine, log_decision_process=False)
    rules = [
        ("AADHAAR", r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b", .85, []),
        ("PAN", r"\b[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]\b", .9, []),
        ("PHONE_NUMBER", r"(?<!\w)(?:(?:\+91|0091)[ -]?|0)?[6-9](?:[ -]?\d){9}\b", .82, []),
        ("IN_PASSPORT_NUMBER", r"\b[A-Z][1-9]\d{6}\b", .28, ["passport"]),
        ("BANK_ACCOUNT", r"\b\d{9,18}\b", .25, ["account", "bank"]),
    ]
    for entity, regex, score, context in rules:
        cls = AadhaarRecognizer if entity == "AADHAAR" else PatternRecognizer
        result.registry.add_recognizer(cls(supported_entity=entity,
            patterns=[Pattern(entity, regex, score)], context=context, global_regex_flags=0))
    return result

def categories() -> list[str]:
    return sorted(set(analyzer().get_supported_entities(language="en")))
