import torch
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
import os
from PIL import Image
import pickle
from sklearn.decomposition import PCA
import networkx as nx
from scipy.stats import entropy

class StudentScoreCalculator:
    def __init__(self, category_weights, embedding_dim=50, pca_model_path="pca_model.pkl", ablation_mode="None", drawing_pca_dim=32, drawing_pca_path="drawing_pca.pkl"):
        self.category_weights = category_weights
        self.ablation_mode = ablation_mode
        self.embedding_dim = embedding_dim
        self.drawing_pca_dim = drawing_pca_dim

        from sentence_transformers import SentenceTransformer
        print("[INFO] Initializing Sentence Transformer model...")
        self.embedding_model = SentenceTransformer('all-mpnet-base-v2')

        self.pca_model_path = pca_model_path
        self.drawing_pca_path = drawing_pca_path

        if os.path.exists(self.pca_model_path):
            with open(self.pca_model_path, "rb") as f:
                self.pca = pickle.load(f)
        else:
            self.pca = None

        if os.path.exists(self.drawing_pca_path):
            with open(self.drawing_pca_path, "rb") as f:
                self.drawing_pca = pickle.load(f)
        else:
            self.drawing_pca = None
            
        print("[INFO] Using simplified image features instead of ResNet18")

    def train_pca(self, text_samples):
        embeddings = self.embedding_model.encode(text_samples)
        self.pca = PCA(n_components=self.embedding_dim)
        self.pca.fit(embeddings)
        with open(self.pca_model_path, "wb") as f:
            pickle.dump(self.pca, f)

    def train_drawing_pca(self, image_paths):
        print("[INFO] Training PCA for drawing features...")
        features = []
        for path in image_paths:
            feat = self.extract_drawing_feature_raw(path)
            features.append(feat)
        features = np.array(features)
        self.drawing_pca = PCA(n_components=self.drawing_pca_dim)
        self.drawing_pca.fit(features)
        with open(self.drawing_pca_path, "wb") as f:
            pickle.dump(self.drawing_pca, f)

    def reduce_text_embedding(self, text):
        if "no_text_embedding" in self.ablation_mode:
            return []
        embedding = self.embedding_model.encode([text])
        if "raw_text_embedding" in self.ablation_mode or self.pca is None:
            return embedding[0][:self.embedding_dim]
        return self.pca.transform(embedding)[0]

    def extract_drawing_feature_raw(self, image_path):
        try:
            # Check if the image path exists
            if not os.path.exists(image_path):
                # Try to find the file just by the basename
                basename = os.path.basename(image_path)
                possible_paths = [
                    f"./Data_Sample/img/{basename}",
                    f"./img/{basename}",
                    f"./data/img/{basename}"
                ]
                
                for path in possible_paths:
                    if os.path.exists(path):
                        image_path = path
                        break
                else:
                    print(f"[WARNING] Could not find image {image_path}")
                    return np.zeros(512)
            
            # Use simple image features instead of ResNet
            try:
                image = Image.open(image_path).convert("RGB")
                # Resize to a standard size
                image = image.resize((224, 224))
                # Convert to numpy array and normalize
                img_array = np.array(image) / 255.0
                # Extract simple features: average color channels and some statistics
                features = []
                # Average RGB values
                features.extend(np.mean(img_array, axis=(0,1)))
                # Standard deviation of RGB values
                features.extend(np.std(img_array, axis=(0,1)))
                # Flatten and take some pixel samples
                flat_img = img_array.flatten()
                sample_indices = np.linspace(0, len(flat_img)-1, 506).astype(int)
                features.extend(flat_img[sample_indices])
                
                return np.array(features)
            except Exception as e:
                print(f"[WARNING] Error processing image: {e}")
                return np.zeros(512)
        except Exception as e:
            print(f"[WARNING] Could not load image {image_path}: {e}")
            return np.zeros(512)

    def extract_drawing_feature(self, image_path):
        raw_feature = self.extract_drawing_feature_raw(image_path)
        if self.drawing_pca is not None:
            return self.drawing_pca.transform([raw_feature])[0]
        else:
            return raw_feature[:self.drawing_pca_dim]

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

        if "drawing_cnn_only" in self.ablation_mode:
            features.extend(self.extract_drawing_feature(item['path']))
        elif "no_drawing" not in self.ablation_mode:
            features.append(item.get("Drawing Elements counts", 0))

        if "no_textual" not in self.ablation_mode:
            features.append(item.get("Written Text length", 0))
            features.append(item.get("Drawing Average", 0) + item.get("Writing Average", 0))

        written_text = item.get("Written Text", "")
        features.extend(self.reduce_text_embedding(written_text))

        print(f"[INFO] Feature vector length: {len(features)} (Ablation mode: {self.ablation_mode})")
        return features
