import json


def _get_question_type_id(question_id):
    if not isinstance(question_id, str):
        return None
    parts = question_id.split('.')
    if len(parts) >= 2:
        return '.'.join(parts[:2])
    return question_id


def _load_reference_graphs(graph_path):
    if not graph_path:
        return {}
    try:
        with open(graph_path, 'r', encoding='utf-8') as f:
            records = json.load(f)
    except FileNotFoundError:
        print(f"[WARN] Reference graph file not found: {graph_path}. Continuing with empty reference graphs.")
        return {}
    except json.JSONDecodeError:
        print(f"[WARN] Reference graph file is not valid JSON: {graph_path}. Continuing with empty reference graphs.")
        return {}

    reference_graphs = {}
    for item in records:
        if not isinstance(item, dict):
            continue
        question_id = item.get('question_id')
        if question_id:
            # store the original graph and also index by question-type (first two parts)
            graph = item.get('graph', {}) or {}
            reference_graphs[question_id] = graph
            # derive question type id (e.g., 'EV.11' from 'EV.11.101.1')
            parts = str(question_id).split('.')
            if len(parts) >= 2:
                qtype = '.'.join(parts[:2])
                # only set type mapping if not already present (prefer first-listed GT)
                reference_graphs.setdefault(qtype, graph)
    return reference_graphs


def load_data(json_file_path, ground_truth_path=None):
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    reference_graphs = _load_reference_graphs(ground_truth_path)
    normalized = []
    matched_reference_graphs = 0

    for item in data:
        if not isinstance(item, dict):
            continue

        question_id = item.get('question_id') or item.get('Question ID')
        question_type_id = _get_question_type_id(question_id)

        item['question_id'] = question_id
        item['question_type_id'] = question_type_id
        # Attach reference graph (if available). Convert graphs to use node categories
        ref_graph = reference_graphs.get(question_id) or reference_graphs.get(question_type_id)
        def _graph_map_to_categories(g):
            if not g or not isinstance(g, dict):
                return g or {}
            node_cat = g.get('node_categories', {}) or {}

            # Map an individual node label to its category (fallback to label)
            def label_to_cat(label):
                return node_cat.get(label, label)

            new_g = dict(g)  # shallow copy

            # Map edges (list of [src, tgt])
            edges = g.get('edges', []) or []
            mapped_edges = []
            for e in edges:
                if isinstance(e, (list, tuple)) and len(e) >= 2:
                    mapped_edges.append([label_to_cat(e[0]), label_to_cat(e[1])])
            new_g['edges'] = mapped_edges

            # Map adjacency_list keys and values
            adj = g.get('adjacency_list', {}) or {}
            new_adj = {}
            for k, vals in adj.items():
                new_k = label_to_cat(k)
                new_vals = [label_to_cat(v) for v in (vals or [])]
                # accumulate because multiple original keys may map to same category
                if new_k in new_adj:
                    new_adj[new_k].extend(new_vals)
                else:
                    new_adj[new_k] = list(new_vals)
            # deduplicate adjacency list values
            for k in list(new_adj.keys()):
                new_adj[k] = list(dict.fromkeys(new_adj[k]))
            new_g['adjacency_list'] = new_adj

            # Map raw_edges_by_id if present and node_id_to_label exists
            raw = g.get('raw_edges_by_id', []) or []
            node_id_to_label = g.get('node_id_to_label', {}) or {}
            mapped_raw = []
            for r in raw:
                src = r.get('source')
                tgt = r.get('target')
                src_label = node_id_to_label.get(src, src)
                tgt_label = node_id_to_label.get(tgt, tgt)
                mapped_raw.append({
                    'source': label_to_cat(src_label),
                    'target': label_to_cat(tgt_label)
                })
            if mapped_raw:
                new_g['raw_edges_by_id'] = mapped_raw

            return new_g

        item['reference_graph'] = _graph_map_to_categories(ref_graph)
        ref_edges = ((item['reference_graph'] or {}).get('edges') or []) if isinstance(item['reference_graph'], dict) else []
        if ref_edges:
            matched_reference_graphs += 1

        score = item.get('Adjusted Human Score')

        try:
            score_value = float(score)
        except (TypeError, ValueError):
            score_value = 0.0

        item['score'] = round(min(max(score_value, 0.0), 4.0), 2)
        item['grammar_score'] = float(item.get('Grammar Score Average', 0.0))
        item['written_text'] = item.get('Written Text', '')
        item['written_text_length'] = int(item.get('Written Text Length') or len(item['written_text'].split()) or len(item['written_text']))
        item['graph'] = item.get('graph', {}) or {}
        # Convert the student's own graph to category-based representation as well
        try:
            item['graph'] = _graph_map_to_categories(item['graph'])
        except Exception:
            # if mapping fails, leave the original
            pass

        normalized.append(item)

    if ground_truth_path:
        total = len(normalized)
        print(
            f"[INFO] Reference graph coverage: {matched_reference_graphs}/{total} "
            "records have a non-empty matched reference graph."
        )

    return normalized