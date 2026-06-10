"""Knowledge graph loader, validator, and entity extraction."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import jsonschema


@dataclass
class Entity:
    id: str
    name: str
    type: str = ""
    aliases: list[str] = field(default_factory=list)


@dataclass
class Relation:
    head: str
    relation: str
    tail: str


@dataclass
class Community:
    id: str
    members: list[str]
    summary: str


class GraphIndexer:
    """Loads and indexes a knowledge graph JSON file."""

    def __init__(self, graph_path: str | Path, schema_path: str | Path | None = None) -> None:
        self.graph_path = Path(graph_path)
        if schema_path is None:
            schema_path = self.graph_path.parent / "knowledge_graph.schema.json"
        self.schema_path = Path(schema_path)

        self.entities: dict[str, Entity] = {}
        self.relations: list[Relation] = []
        self.communities: list[Community] = []
        self.adjacency: dict[str, list[tuple[str, str, str]]] = {}
        self._name_index: dict[str, str] = {}

        self._load()

    def _load(self) -> None:
        if not self.graph_path.exists():
            raise FileNotFoundError(
                f"Knowledge graph not found at {self.graph_path}. "
                "Place your knowledge_graph.json at this path."
            )

        with open(self.graph_path, encoding="utf-8") as f:
            data = json.load(f)

        if self.schema_path.exists():
            with open(self.schema_path, encoding="utf-8") as f:
                schema = json.load(f)
            jsonschema.validate(data, schema)

        for e in data.get("entities", []):
            entity = Entity(
                id=e["id"],
                name=e["name"],
                type=e.get("type", ""),
                aliases=e.get("aliases", []),
            )
            self.entities[entity.id] = entity
            self._name_index[entity.name.lower()] = entity.id
            for alias in entity.aliases:
                self._name_index[alias.lower()] = entity.id

        for r in data.get("relations", []):
            rel = Relation(head=r["head"], relation=r["relation"], tail=r["tail"])
            self.relations.append(rel)
            self.adjacency.setdefault(rel.head, []).append((rel.relation, rel.tail, "out"))
            self.adjacency.setdefault(rel.tail, []).append((rel.relation, rel.head, "in"))

        for c in data.get("communities", []):
            self.communities.append(
                Community(id=c["id"], members=c["members"], summary=c["summary"])
            )

    def extract_entities(self, query: str) -> list[str]:
        """Extract entity IDs from query via keyword/alias matching."""
        query_lower = query.lower()
        found: set[str] = set()

        for name, entity_id in self._name_index.items():
            if len(name) < 2:
                continue
            pattern = r"\b" + re.escape(name) + r"\b"
            if re.search(pattern, query_lower):
                found.add(entity_id)

        return list(found)

    def get_entity(self, entity_id: str) -> Entity | None:
        return self.entities.get(entity_id)

    def get_neighbors(self, entity_id: str) -> list[tuple[str, str, str]]:
        return self.adjacency.get(entity_id, [])

    def get_communities_for_entities(self, entity_ids: set[str]) -> list[Community]:
        return [c for c in self.communities if entity_ids & set(c.members)]

    def format_entity(self, entity_id: str) -> str:
        entity = self.entities.get(entity_id)
        if not entity:
            return entity_id
        label = f"{entity.name} ({entity.type})" if entity.type else entity.name
        return label

    def format_triple(self, head: str, relation: str, tail: str) -> str:
        return f"{self.format_entity(head)} --[{relation}]--> {self.format_entity(tail)}"
