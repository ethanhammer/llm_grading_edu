import torch
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
import os
import pickle
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer
import networkx as nx
from scipy.stats import entropy

class StudentScoreCalculator:    
    def __init__(self, category_weights, embedding_dim=50, pca_model_path="pca_model.pkl", ablation_mode="None", print_graphs=False):
        self.category_weights = category_weights
        self.ablation_mode = ablation_mode
        self.embedding_dim = embedding_dim
        self.print_graphs = print_graphs


        print("[INFO] Initializing Sentence Transformer model...")
        self.embedding_model = SentenceTransformer('all-mpnet-base-v2')

        self.pca_model_path = pca_model_path

        if os.path.exists(self.pca_model_path):
            with open(self.pca_model_path, "rb") as f:
                self.pca = pickle.load(f)
        else:
            self.pca = None

    def _normalize_label(self, label, node_categories=None):
        if label is None:
            return ""
        if isinstance(label, str):
            text = label.strip()
        else:
            text = str(label).strip()
        if node_categories:
            mapped = node_categories.get(text)
            if mapped is not None:
                text = str(mapped)
        return " ".join(text.lower().split())

    def _collect_graph_tokens(self, graph):
        if not graph or not isinstance(graph, dict):
            return set(), set(), set()

        node_categories = graph.get('node_categories', {}) or {}
        nodes = set()
        directed_edges = set()
        undirected_edges = set()

        def add_edge(src, tgt):
            src_label = self._normalize_label(src, node_categories)
            tgt_label = self._normalize_label(tgt, node_categories)
            if not src_label and not tgt_label:
                return
            if src_label:
                nodes.add(src_label)
            if tgt_label:
                nodes.add(tgt_label)
            if src_label and tgt_label:
                directed_edges.add((src_label, tgt_label))
                if src_label != tgt_label:
                    undirected_edges.add(tuple(sorted((src_label, tgt_label))))
                else:
                    undirected_edges.add((src_label, src_label))

        for edge in graph.get('edges', []) or []:
            if isinstance(edge, (list, tuple)) and len(edge) >= 2:
                add_edge(edge[0], edge[1])

        adjacency = graph.get('adjacency_list', {}) or {}
        for src, targets in adjacency.items():
            for tgt in targets or []:
                add_edge(src, tgt)

        return nodes, directed_edges, undirected_edges

    def calculate_graph_similarity(self, item):
        """Compute a soft graph similarity between the student's graph and the reference GT graph.
        The score combines node overlap with directed and undirected edge overlap so that
        semantically related graphs receive non-zero similarity even when the exact edge labels
        differ slightly.
        Returns a float in [0, 1].
        """
        if "no_graph" in self.ablation_mode or "no_graph_similarity" in self.ablation_mode:
            return 0.0

        student_graph = item.get('graph', {}) or {}
        ref_graph = item.get('reference_graph', {}) or {}

        student_nodes, student_edges, student_undirected_edges = self._collect_graph_tokens(student_graph)
        ref_nodes, ref_edges, ref_undirected_edges = self._collect_graph_tokens(ref_graph)

        # if self.print_graphs:
        #     qid = item.get('question_id', '<no-id>')
        #     print(f"[GRAPH-COMPARE] question_id={qid}")
        #     print("  student edges:", sorted(list(student_edges)))
        #     print("  reference edges:", sorted(list(ref_edges)))

        if not student_nodes and not ref_nodes and not student_edges and not ref_edges:
            return 1.0

        node_union = student_nodes | ref_nodes
        node_similarity = 0.0 if not node_union else len(student_nodes & ref_nodes) / len(node_union)

        edge_union = student_edges | ref_edges
        edge_similarity = 0.0 if not edge_union else len(student_edges & ref_edges) / len(edge_union)

        undirected_union = student_undirected_edges | ref_undirected_edges
        undirected_similarity = 0.0 if not undirected_union else len(student_undirected_edges & ref_undirected_edges) / len(undirected_union)

        edge_similarity = max(edge_similarity, undirected_similarity)
        similarity = 0.5 * node_similarity + 0.5 * edge_similarity

        # print(f"[DEBUG] Graph similarity: node={node_similarity:.3f}, edge={edge_similarity:.3f}, combined={similarity:.3f}")
        return round(float(similarity), 6)

    def train_pca(self, text_samples):
        embeddings = self.embedding_model.encode(text_samples)
        self.pca = PCA(n_components=self.embedding_dim)
        self.pca.fit(embeddings)
        with open(self.pca_model_path, "wb") as f:
            pickle.dump(self.pca, f)

    def reduce_text_embedding(self, text):
        if "no_text_embedding" in self.ablation_mode:
            return []
        embedding = self.embedding_model.encode([text])
        if "raw_text_embedding" in self.ablation_mode or self.pca is None:
            return embedding[0][:self.embedding_dim]
        return self.pca.transform(embedding)[0]


    def calculate_graph_features(self, item):
        edges = item['graph']['edges']
        if not edges:
            return [0]*11  # This could skew results if many items have no edges

        G = nx.DiGraph()
        G.add_edges_from(edges)
        num_nodes = G.number_of_nodes()
        num_edges = G.number_of_edges()
        density = nx.density(G)
        avg_degree = np.mean([d for _, d in G.degree()])

        try:
            avg_path_length = nx.average_shortest_path_length(G)
        except:
            avg_path_length = 0

        try:
            clustering_coeff = nx.average_clustering(G.to_undirected())
        except:
            clustering_coeff = 0

        try:
            from networkx.algorithms.dag import dag_longest_path_length
            longest_path = dag_longest_path_length(G)
        except:
            longest_path = 0

        is_dag = 1 if nx.is_directed_acyclic_graph(G) else 0
        edge_per_node = num_edges / num_nodes if num_nodes > 0 else 0
        out_degrees = [G.out_degree(n) for n in G.nodes()]
        out_entropy = entropy(out_degrees) if len(out_degrees) > 1 else 0

        return [
            num_nodes, num_edges, density, avg_degree,
            avg_path_length, clustering_coeff,
            longest_path, is_dag, edge_per_node, out_entropy,
            0  # path_completeness placeholder
        ]

    def calculate_features(self, item):
        features = []

        if "no_graph" not in self.ablation_mode:
            features.extend(self.calculate_graph_features(item))
            # add explicit graph similarity against reference GT (if available)
            features.append(self.calculate_graph_similarity(item))

        if "no_textual" not in self.ablation_mode:
            features.append(item.get("Written Text length", 0))
            features.append(item.get("Drawing Average", 0) + item.get("Writing Average", 0))

        written_text = item.get("Written Text", "")
        features.extend(self.reduce_text_embedding(written_text))

        # print(f"[INFO] Feature vector length: {len(features)} (Ablation mode: {self.ablation_mode})")
        return features
