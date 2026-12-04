from collections import Counter
from dataclasses import dataclass
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig
from detection import analyzer, categories

@dataclass(frozen=True)
class Policy:
    detection: bool = True
    automatic: bool = True
    strategy: str = "Entity"
    entities: tuple[str, ...] | None = None
    threshold: float = .4

    def permits_indexing(self) -> bool:
        return (self.detection and self.automatic and self.strategy in {"Entity", "Full"}
                and self.threshold <= .4 and
                (self.entities is None or set(self.entities) == set(categories())))

LABELS = {"EMAIL_ADDRESS": "EMAIL", "PHONE_NUMBER": "PHONE", "IN_AADHAAR": "AADHAAR",
          "IN_PAN": "PAN", "IN_BANK_ACCOUNT": "BANK_ACCOUNT"}

def partial(value: str) -> str:
    local, sep, domain = value.partition("@")
    if sep:
        return local[:min(3, len(local)-1)] + "****@" + domain
    return "****" + (value[-2:] if len(value) > 4 else "")

def protect(text: str, policy: Policy = Policy()) -> tuple[str, dict[str, int], int]:
    if not policy.detection or policy.entities == ():
        return text, {}, 0
    hits = analyzer().analyze(text=text, language="en", entities=policy.entities,
                              score_threshold=policy.threshold)
    # Bare five-digit invoice references are occasionally classified as dates by spaCy.
    hits = [h for h in hits if not (h.entity_type == "DATE_TIME"
            and text[h.start:h.end].isdigit() and h.end - h.start == 5
            and text[:h.start].rstrip().lower().endswith(("invoice", "reference")))]
    # Prefer a validated or context-supported identifier over a generic NLP
    # classification only when both cover precisely the same characters.
    specific = {"BANK_ACCOUNT", "IN_PASSPORT_NUMBER", "PAN", "AADHAAR"}
    exact = {(h.start, h.end) for h in hits if h.entity_type in specific}
    hits = [h for h in hits if h.entity_type in specific or (h.start, h.end) not in exact]
    operators = {}
    for hit in hits:
        label = LABELS.get(hit.entity_type, hit.entity_type)
        token = "[REDACTED]" if policy.strategy == "Full" else f"[{label}]"
        operators[hit.entity_type] = (OperatorConfig("custom", {"lambda": partial})
            if policy.strategy == "Partial" else OperatorConfig("replace", {"new_value": token}))
    result = AnonymizerEngine().anonymize(text=text, analyzer_results=hits,
                                          operators=operators, merge_entities_with_spaces=False)
    counts = dict(Counter(LABELS.get(i.entity_type, i.entity_type) for i in result.items))
    return (result.text, counts, len(result.items)) if policy.automatic else (text, counts, 0)
