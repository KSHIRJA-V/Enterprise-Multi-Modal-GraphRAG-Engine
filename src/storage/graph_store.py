"""
Graph Storage Layer: Abstract interface with Neo4j and NetworkX implementations.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Set, Tuple
import networkx as nx
from src.models.schema import Entity, Relation, KnowledgeGraphData
from config.logging_config import logger


class BaseGraphStore(ABC):
    @abstractmethod
    def add_entity(self, entity: Entity) -> None:
        pass

    @abstractmethod
    def add_relation(self, relation: Relation) -> None:
        pass

    @abstractmethod
    def get_entity(self, name_or_id: str) -> Optional[Entity]:
        pass

    @abstractmethod
    def get_neighbors(self, entity_name: str, max_hops: int = 1) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    def find_path(self, source_name: str, target_name: str, max_hops: int = 3) -> List[List[str]]:
        pass

    @abstractmethod
    def query_subgraph(self, entity_names: List[str], max_hops: int = 2) -> KnowledgeGraphData:
        pass

    @abstractmethod
    def get_all_graph_data(self) -> KnowledgeGraphData:
        pass

    @abstractmethod
    def clear(self) -> None:
        pass


class NetworkXGraphStore(BaseGraphStore):
    """
    In-memory graph store using NetworkX for zero-dependency local execution,
    multi-hop neighborhood queries, and shortest path traversals.
    """

    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self.entities: Dict[str, Entity] = {} # name.lower() -> Entity
        self.relations: Dict[str, Relation] = {} # rel_id -> Relation
        logger.info("Initialized NetworkX In-Memory Graph Store.")

    def _normalize_key(self, name: str) -> str:
        return name.strip().lower()

    def add_entity(self, entity: Entity) -> None:
        key = self._normalize_key(entity.name)
        if key in self.entities:
            # Merge entity data
            existing = self.entities[key]
            existing.chunk_ids = list(set(existing.chunk_ids + entity.chunk_ids))
            existing.aliases = list(set(existing.aliases + entity.aliases))
            if entity.description and len(entity.description) > len(existing.description or ""):
                existing.description = entity.description
            existing.properties.update(entity.properties)
        else:
            self.entities[key] = entity

        # Update node in networkx
        self.graph.add_node(
            entity.name,
            id=entity.id,
            entity_type=entity.entity_type,
            description=entity.description or "",
            chunk_ids=self.entities[key].chunk_ids,
            properties=self.entities[key].properties
        )

    def add_relation(self, relation: Relation) -> None:
        # Ensure source and target nodes exist
        src_key = self._normalize_key(relation.source_name)
        tgt_key = self._normalize_key(relation.target_name)

        if src_key not in self.entities:
            self.add_entity(Entity(name=relation.source_name, entity_type="CONCEPT"))
        if tgt_key not in self.entities:
            self.add_entity(Entity(name=relation.target_name, entity_type="CONCEPT"))

        self.relations[relation.id] = relation

        self.graph.add_edge(
            relation.source_name,
            relation.target_name,
            key=relation.id,
            relation_type=relation.relation_type,
            description=relation.description or "",
            weight=relation.weight,
            chunk_ids=relation.chunk_ids,
            properties=relation.properties
        )

    def get_entity(self, name_or_id: str) -> Optional[Entity]:
        key = self._normalize_key(name_or_id)
        if key in self.entities:
            return self.entities[key]
        for ent in self.entities.values():
            if ent.id == name_or_id or name_or_id.lower() in [a.lower() for a in ent.aliases]:
                return ent
        return None

    def get_neighbors(self, entity_name: str, max_hops: int = 1) -> List[Dict[str, Any]]:
        norm = self._normalize_key(entity_name)
        matched_node = None
        for n in self.graph.nodes:
            if self._normalize_key(n) == norm:
                matched_node = n
                break

        if not matched_node:
            return []

        # Use undirected ego_graph for multi-directional multi-hop expansion
        undirected_g = self.graph.to_undirected()
        ego = nx.ego_graph(undirected_g, matched_node, radius=max_hops)

        results = []
        for u, v, data in self.graph.edges(ego.nodes(), data=True):
            if v in ego.nodes():
                results.append({
                    "source": u,
                    "target": v,
                    "relation_type": data.get("relation_type", "RELATED_TO"),
                    "description": data.get("description", ""),
                    "chunk_ids": data.get("chunk_ids", []),
                    "weight": data.get("weight", 1.0)
                })
        return results

    def find_path(self, source_name: str, target_name: str, max_hops: int = 3) -> List[List[str]]:
        src_node, tgt_node = None, None
        for n in self.graph.nodes:
            if self._normalize_key(n) == self._normalize_key(source_name):
                src_node = n
            if self._normalize_key(n) == self._normalize_key(target_name):
                tgt_node = n

        if not src_node or not tgt_node:
            return []

        undirected = self.graph.to_undirected()
        try:
            paths = list(nx.all_simple_paths(undirected, source=src_node, target=tgt_node, cutoff=max_hops))
            return paths
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

    def query_subgraph(self, entity_names: List[str], max_hops: int = 2) -> KnowledgeGraphData:
        matched_nodes = set()
        for name in entity_names:
            for n in self.graph.nodes:
                if self._normalize_key(n) == self._normalize_key(name):
                    matched_nodes.add(n)

        if not matched_nodes:
            return KnowledgeGraphData(nodes=[], edges=[], summary_stats={"num_nodes": 0, "num_edges": 0})

        subgraph_nodes = set()
        undirected_g = self.graph.to_undirected()
        for node in matched_nodes:
            ego = nx.ego_graph(undirected_g, node, radius=max_hops)
            subgraph_nodes.update(ego.nodes())

        nodes_data = []
        for n in subgraph_nodes:
            attr = self.graph.nodes[n]
            nodes_data.append({
                "id": n,
                "label": n,
                "type": attr.get("entity_type", "CONCEPT"),
                "description": attr.get("description", ""),
                "chunk_ids": attr.get("chunk_ids", [])
            })

        edges_data = []
        for u, v, data in self.graph.edges(subgraph_nodes, data=True):
            if v in subgraph_nodes:
                edges_data.append({
                    "source": u,
                    "target": v,
                    "label": data.get("relation_type", "RELATED_TO"),
                    "description": data.get("description", ""),
                    "chunk_ids": data.get("chunk_ids", [])
                })

        return KnowledgeGraphData(
            nodes=nodes_data,
            edges=edges_data,
            summary_stats={
                "num_nodes": len(nodes_data),
                "num_edges": len(edges_data),
                "seed_entities": list(matched_nodes)
            }
        )

    def get_all_graph_data(self) -> KnowledgeGraphData:
        nodes_data = []
        for n in self.graph.nodes:
            attr = self.graph.nodes[n]
            nodes_data.append({
                "id": n,
                "label": n,
                "type": attr.get("entity_type", "CONCEPT"),
                "description": attr.get("description", ""),
                "chunk_ids": attr.get("chunk_ids", [])
            })

        edges_data = []
        for u, v, data in self.graph.edges(data=True):
            edges_data.append({
                "source": u,
                "target": v,
                "label": data.get("relation_type", "RELATED_TO"),
                "description": data.get("description", ""),
                "chunk_ids": data.get("chunk_ids", [])
            })

        return KnowledgeGraphData(
            nodes=nodes_data,
            edges=edges_data,
            summary_stats={"num_nodes": len(nodes_data), "num_edges": len(edges_data)}
        )

    def clear(self) -> None:
        self.graph.clear()
        self.entities.clear()
        self.relations.clear()
        logger.info("Cleared NetworkX Graph Store.")


class Neo4jGraphStore(BaseGraphStore):
    """
    Production Neo4j Graph Store for enterprise scalability with Cypher queries.
    """

    def __init__(self, uri: str, username: str, password: str, database: str = "neo4j"):
        self.uri = uri
        self.username = username
        self.password = password
        self.database = database
        self._driver = None
        self._connect()

    def _connect(self):
        try:
            from neo4j import GraphDatabase
            self._driver = GraphDatabase.driver(self.uri, auth=(self.username, self.password))
            with self._driver.session(database=self.database) as session:
                session.run("RETURN 1")
            self._init_constraints()
            logger.info(f"Connected successfully to Neo4j at {self.uri}")
        except Exception as e:
            logger.warning(f"Could not connect to Neo4j ({e}). Operating in degraded/fallback mode.")
            self._driver = None

    def _init_constraints(self):
        if not self._driver:
            return
        with self._driver.session(database=self.database) as session:
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE")
            session.run("CREATE INDEX IF NOT EXISTS FOR (e:Entity) ON (e.entity_type)")

    def add_entity(self, entity: Entity) -> None:
        if not self._driver:
            return
        query = """
        MERGE (e:Entity {name: $name})
        ON CREATE SET e.id = $id, e.entity_type = $entity_type, e.description = $description, 
                      e.chunk_ids = $chunk_ids, e.created_at = timestamp()
        ON MATCH SET e.chunk_ids = apoc.coll.toSet(e.chunk_ids + $chunk_ids),
                     e.description = CASE WHEN size($description) > size(e.description) THEN $description ELSE e.description END
        """
        with self._driver.session(database=self.database) as session:
            session.run(
                query,
                id=entity.id,
                name=entity.name,
                entity_type=entity.entity_type,
                description=entity.description or "",
                chunk_ids=entity.chunk_ids
            )

    def add_relation(self, relation: Relation) -> None:
        if not self._driver:
            return
        rel_type = "".join(c if c.isalnum() or c == '_' else '_' for c in relation.relation_type.upper())
        query = f"""
        MERGE (s:Entity {{name: $source_name}})
        MERGE (t:Entity {{name: $target_name}})
        MERGE (s)-[r:{rel_type}]->(t)
        ON CREATE SET r.id = $id, r.description = $description, r.chunk_ids = $chunk_ids, r.weight = $weight
        ON MATCH SET r.chunk_ids = apoc.coll.toSet(r.chunk_ids + $chunk_ids)
        """
        with self._driver.session(database=self.database) as session:
            session.run(
                query,
                source_name=relation.source_name,
                target_name=relation.target_name,
                id=relation.id,
                description=relation.description or "",
                chunk_ids=relation.chunk_ids,
                weight=relation.weight
            )

    def get_entity(self, name_or_id: str) -> Optional[Entity]:
        if not self._driver:
            return None
        query = """
        MATCH (e:Entity)
        WHERE toLower(e.name) = toLower($query) OR e.id = $query
        RETURN e.id AS id, e.name AS name, e.entity_type AS entity_type, 
               e.description AS description, e.chunk_ids AS chunk_ids
        LIMIT 1
        """
        with self._driver.session(database=self.database) as session:
            record = session.run(query, query=name_or_id).single()
            if record:
                return Entity(
                    id=record["id"],
                    name=record["name"],
                    entity_type=record["entity_type"],
                    description=record["description"],
                    chunk_ids=record["chunk_ids"] or []
                )
        return None

    def get_neighbors(self, entity_name: str, max_hops: int = 1) -> List[Dict[str, Any]]:
        if not self._driver:
            return []
        query = f"""
        MATCH (s:Entity)
        WHERE toLower(s.name) = toLower($name)
        MATCH (s)-[r*1..{max_hops}]-(t:Entity)
        UNWIND r AS rel
        RETURN startNode(rel).name AS source, endNode(rel).name AS target, 
               type(rel) AS relation_type, rel.description AS description, 
               rel.chunk_ids AS chunk_ids, rel.weight AS weight
        LIMIT 50
        """
        results = []
        with self._driver.session(database=self.database) as session:
            for rec in session.run(query, name=entity_name):
                results.append({
                    "source": rec["source"],
                    "target": rec["target"],
                    "relation_type": rec["relation_type"],
                    "description": rec["description"] or "",
                    "chunk_ids": rec["chunk_ids"] or [],
                    "weight": rec["weight"] or 1.0
                })
        return results

    def find_path(self, source_name: str, target_name: str, max_hops: int = 3) -> List[List[str]]:
        if not self._driver:
            return []
        query = f"""
        MATCH (s:Entity), (t:Entity)
        WHERE toLower(s.name) = toLower($source_name) AND toLower(t.name) = toLower($target_name)
        MATCH p = allShortestPaths((s)-[*1..{max_hops}]-(t))
        RETURN [n in nodes(p) | n.name] AS path
        LIMIT 10
        """
        paths = []
        with self._driver.session(database=self.database) as session:
            for rec in session.run(query, source_name=source_name, target_name=target_name):
                paths.append(rec["path"])
        return paths

    def query_subgraph(self, entity_names: List[str], max_hops: int = 2) -> KnowledgeGraphData:
        if not self._driver:
            return KnowledgeGraphData()
        query = f"""
        MATCH (s:Entity)
        WHERE toLower(s.name) IN [x IN $names | toLower(x)]
        MATCH path = (s)-[*0..{max_hops}]-(t:Entity)
        WITH collect(path) AS paths
        CALL apoc.convert.toTree(paths) YIELD value
        RETURN value
        """
        # Alternatively flat query
        flat_query = f"""
        MATCH (s:Entity)
        WHERE toLower(s.name) IN [x IN $names | toLower(x)]
        MATCH (s)-[r*1..{max_hops}]-(t:Entity)
        UNWIND r AS rel
        WITH startNode(rel) AS sn, endNode(rel) AS tn, rel
        RETURN DISTINCT sn.name AS src, sn.entity_type AS src_type, sn.description AS src_desc, sn.chunk_ids AS src_chunks,
                        tn.name AS tgt, tn.entity_type AS tgt_type, tn.description AS tgt_desc, tn.chunk_ids AS tgt_chunks,
                        type(rel) AS rel_type, rel.description AS rel_desc, rel.chunk_ids AS rel_chunks
        LIMIT 100
        """
        nodes_dict = {}
        edges_data = []
        with self._driver.session(database=self.database) as session:
            for rec in session.run(flat_query, names=entity_names):
                src = rec["src"]
                tgt = rec["tgt"]
                if src not in nodes_dict:
                    nodes_dict[src] = {"id": src, "label": src, "type": rec["src_type"], "description": rec["src_desc"], "chunk_ids": rec["src_chunks"] or []}
                if tgt not in nodes_dict:
                    nodes_dict[tgt] = {"id": tgt, "label": tgt, "type": rec["tgt_type"], "description": rec["tgt_desc"], "chunk_ids": rec["tgt_chunks"] or []}
                edges_data.append({
                    "source": src,
                    "target": tgt,
                    "label": rec["rel_type"],
                    "description": rec["rel_desc"] or "",
                    "chunk_ids": rec["rel_chunks"] or []
                })

        return KnowledgeGraphData(
            nodes=list(nodes_dict.values()),
            edges=edges_data,
            summary_stats={"num_nodes": len(nodes_dict), "num_edges": len(edges_data)}
        )

    def get_all_graph_data(self) -> KnowledgeGraphData:
        if not self._driver:
            return KnowledgeGraphData()
        query = """
        MATCH (s:Entity)-[r]->(t:Entity)
        RETURN s.name AS src, s.entity_type AS src_type, s.description AS src_desc, s.chunk_ids AS src_chunks,
               t.name AS tgt, t.entity_type AS tgt_type, t.description AS tgt_desc, t.chunk_ids AS tgt_chunks,
               type(r) AS rel_type, r.description AS rel_desc, r.chunk_ids AS rel_chunks
        LIMIT 500
        """
        nodes_dict = {}
        edges_data = []
        with self._driver.session(database=self.database) as session:
            for rec in session.run(query):
                src = rec["src"]
                tgt = rec["tgt"]
                if src not in nodes_dict:
                    nodes_dict[src] = {"id": src, "label": src, "type": rec["src_type"], "description": rec["src_desc"], "chunk_ids": rec["src_chunks"] or []}
                if tgt not in nodes_dict:
                    nodes_dict[tgt] = {"id": tgt, "label": tgt, "type": rec["tgt_type"], "description": rec["tgt_desc"], "chunk_ids": rec["tgt_chunks"] or []}
                edges_data.append({
                    "source": src,
                    "target": tgt,
                    "label": rec["rel_type"],
                    "description": rec["rel_desc"] or "",
                    "chunk_ids": rec["rel_chunks"] or []
                })

        return KnowledgeGraphData(
            nodes=list(nodes_dict.values()),
            edges=edges_data,
            summary_stats={"num_nodes": len(nodes_dict), "num_edges": len(edges_data)}
        )

    def clear(self) -> None:
        if not self._driver:
            return
        with self._driver.session(database=self.database) as session:
            session.run("MATCH (n) DETACH DELETE n")
        logger.info("Cleared Neo4j Database.")
