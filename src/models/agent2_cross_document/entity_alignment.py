import re
from collections import defaultdict

class EntityAlignment:

    def __init__(self):

        self.pattern = re.compile(
            r"\b[A-Z][a-zA-Z0-9]*(?:\s+[A-Z][a-zA-Z0-9]*)*\b"
        )

    def extract_entities(self, text):

        entities = self.pattern.findall(text)

        return [
            entity.strip()
            for entity in entities
            if len(entity.strip()) > 1
        ]

    def normalize_entity(self, entity):

        return " ".join(
            entity.lower().split()
        )

    def align(self, documents):

        if isinstance(documents, str):
            documents = [documents]

        aligned_entities = defaultdict(list)

        for doc_id, document in enumerate(documents):

            entities = self.extract_entities(document)

            for entity in entities:

                normalized = self.normalize_entity(entity)

                aligned_entities[normalized].append({
                    "entity": entity,
                    "document_id": doc_id
                })

        return dict(aligned_entities)

    def get_common_entities(self, documents):

        aligned = self.align(documents)

        return {
            entity: mentions
            for entity, mentions in aligned.items()
            if len({
                mention["document_id"]
                for mention in mentions
            }) > 1
        }