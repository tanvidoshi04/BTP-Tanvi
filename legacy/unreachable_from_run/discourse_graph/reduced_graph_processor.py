import re, dgl, torch
from typing import List, Dict

# keep only these seven labels
KEEP_LABELS = {
    # "Background",
    # "Cause",
    # "Contrast",
    "Elaboration",
    # "Evaluation",
    # "Explanation",
    "Joint",
}
BRIDGE = "rst-bridge"

# full 18-label list in the ORIGINAL index order
FULL_LABELS = [
    "Attribution","Background","Cause","Comparison","Condition","Contrast",
    "Elaboration","Enablement","Evaluation","Explanation","Joint",
    "Manner-Means","Same-Unit","Summary","Temporal","TextualOrganization",
    "Topic-Change","Topic-Comment"
]

class RSTGraphProcessor:
    """Token-level RST graph with only the KEEP_LABELS (+ bridge)."""

    _node_pat = re.compile(r"\((\d+):[^=]+=([A-Za-z\-]+):\d+,\s*(\d+):")

    def __init__(self, rst_list: List[dict]):
        self.rst_list = rst_list

        # rel2id uses the original string keys that rgat.py will look up
        self.rel2id = {f"rst-{lbl}": i for i, lbl in enumerate(sorted(KEEP_LABELS))}
        self.rel2id[BRIDGE] = len(self.rel2id)
        self.rel2id["edu-to-bridge"] = len(self.rel2id)  # Add this line
        self.id2rel = {i: r for r, i in self.rel2id.items()}

    # ───── helpers ────────────────────────────────────────────────────
    @staticmethod
    def split_edus(cuts: List[int], tokens: List[str]):
        edus, start = [], 0
        for cut in cuts:
            edus.append(list(range(start, cut)))
            start = cut
        return edus

    @staticmethod
    def pick_rel(logits: List[float]) -> str:
        return FULL_LABELS[int(max(range(len(logits)), key=logits.__getitem__))]

    # ───── main builder ───────────────────────────────────────────────
    def build_graph(self, sample_id: int, tokens: List[str]) -> Dict:
        js   = self.rst_list[sample_id]
        edus = self.split_edus(js["all_segmentation_pred"], tokens)
        edu2tok = {i: tok_ids for i, tok_ids in enumerate(edus, start=1)}

        edges: List[tuple] = []
        for tree_str, logits in zip(js["all_tree_parsing_pred"],
                                    js["all_relation_logits"]):
            for head, rel_txt, dep in self._node_pat.findall(tree_str):
                rel = self.pick_rel(logits) if rel_txt == "span" else rel_txt
                if rel not in KEEP_LABELS:
                    continue                                   # skip unwanted
                rel_key = f"rst-{rel}"
                h, d = int(head), int(dep)
                for s in edu2tok[h]:
                    for t in edu2tok[d]:
                        edges.append((s, t, rel_key))

        # always add bridge
        edges.append((0, len(tokens) - 1, BRIDGE))

        src = torch.tensor([e[0] for e in edges], dtype=torch.int32)
        dst = torch.tensor([e[1] for e in edges], dtype=torch.int32)
        graph = dgl.graph((src, dst), num_nodes=len(tokens), idtype=torch.int32)

        return {
            "graph": graph,
            "edges": edges   # ← list of (src,dst,relation_string)
        }
    #Added by TANVi- for hierarchical graph
    def build_graph_v2(self, sample_id: int, tokens: List[str]) -> Dict:
        js   = self.rst_list[sample_id]
        edus = self.split_edus(js["all_segmentation_pred"], tokens)
        edu2tok = {i: tok_ids for i, tok_ids in enumerate(edus, start=1)}

        edges: List[tuple] = []
        parent_map = {}  # child_edu_idx -> parent_edu_idx

        for tree_str, logits in zip(js["all_tree_parsing_pred"], js["all_relation_logits"]):
            for head, rel_txt, dep in self._node_pat.findall(tree_str):
                rel = self.pick_rel(logits) if rel_txt == "span" else rel_txt
                if rel not in KEEP_LABELS:
                    continue
                rel_key = f"rst-{rel}"
                h, d = int(head), int(dep)
                # Track parent-child relationship
                parent_map[d] = h
                for s in edu2tok[h]:
                    for t in edu2tok[d]:
                        edges.append((s, t, rel_key))

        # always add bridge
        edges.append((0, len(tokens) - 1, BRIDGE))

        src = torch.tensor([e[0] for e in edges], dtype=torch.int32)
        dst = torch.tensor([e[1] for e in edges], dtype=torch.int32)
        graph = dgl.graph((src, dst), num_nodes=len(tokens), idtype=torch.int32)

        # Node features: parent index and depth
        parent_indices = [-1] * len(tokens)  # -1 for root
        depths = [0] * len(tokens)
        edu_depths = {}

        # Compute depth for each EDU
        for edu_idx in edu2tok:
            depth = 0
            cur = edu_idx
            while cur in parent_map:
                cur = parent_map[cur]
                depth += 1
            edu_depths[edu_idx] = depth

        # Assign parent and depth to each token
        for edu_idx, tok_ids in edu2tok.items():
            for tid in tok_ids:
                parent_indices[tid] = edu2tok.get(parent_map.get(edu_idx, None), [-1])[0] if edu_idx in parent_map else -1
                depths[tid] = edu_depths[edu_idx]

        graph.ndata['parent'] = torch.tensor(parent_indices, dtype=torch.int32)
        graph.ndata['depth'] = torch.tensor(depths, dtype=torch.int32)

        return {
            "graph": graph,
            "edges": edges
        }

    def build_graph_bridge(self, sample_id: int, tokens: List[str]) -> Dict:
        js = self.rst_list[sample_id]
        edus = self.split_edus(js["all_segmentation_pred"], tokens)
        edu2tok = {i: tok_ids for i, tok_ids in enumerate(edus, start=1)}
        
        # Calculate total nodes: original tokens + bridge nodes
        num_tokens = len(tokens)
        
        # Initialize lists to track edges and bridge nodes
        edges = []  # (src, dst, relation_string)
        bridge_nodes = []  # Track all bridge node IDs
        bridge_node_counter = 0  # Counter for bridge nodes
        
        # Process each relation from the RST tree
        for tree_str, logits in zip(js["all_tree_parsing_pred"], js["all_relation_logits"]):
            for head, rel_txt, dep in self._node_pat.findall(tree_str):
                rel = self.pick_rel(logits) if rel_txt == "span" else rel_txt
                if rel not in KEEP_LABELS:
                    continue
                rel_key = f"rst-{rel}"
                h, d = int(head), int(dep)
                
                # Create a bridge node for this relation between EDUs
                bridge_id = num_tokens + bridge_node_counter
                bridge_node_counter += 1
                bridge_nodes.append(bridge_id)
                
                # Connect head EDU tokens to bridge node
                for s in edu2tok[h]:
                    edges.append((s, bridge_id, "edu-to-bridge"))
                
                # Connect bridge node to dependent EDU tokens
                for t in edu2tok[d]:
                    edges.append((bridge_id, t, rel_key))
        
        # Always add document-level bridge
        edges.append((0, len(tokens) - 1, BRIDGE))
        
        # Create the graph with extended nodes (tokens + bridge nodes)
        total_nodes = num_tokens + bridge_node_counter
        src = torch.tensor([e[0] for e in edges], dtype=torch.int32)
        dst = torch.tensor([e[1] for e in edges], dtype=torch.int32)
        graph = dgl.graph((src, dst), num_nodes=total_nodes, idtype=torch.int32)
        
        # Add node type feature (0 for tokens, 1 for bridge nodes)
        node_types = torch.zeros(total_nodes, dtype=torch.int32)
        node_types[num_tokens:] = 1
        graph.ndata['type'] = node_types
        
        return {
            "graph": graph,
            "edges": edges,
            "num_original_tokens": num_tokens,
            "bridge_nodes": bridge_nodes
        }