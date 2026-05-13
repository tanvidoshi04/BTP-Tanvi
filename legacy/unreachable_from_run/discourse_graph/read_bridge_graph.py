#!/usr/bin/env python
import torch
import pickle
import argparse
import dgl
from pathlib import Path
from transformers import T5TokenizerFast

def visualize_bridge_graphs(bin_file_path, num_samples=3):
    """Visualize bridge-based graphs from a binary file."""
    
    # Load the binary file
    print(f"Loading graphs from {bin_file_path}...")
    with open(bin_file_path, "rb") as f:
        graph_pedia = pickle.load(f)
    
    # Load tokenizer for decoding
    tokenizer = T5TokenizerFast.from_pretrained("t5-base", use_fast=True)
    
    # Get sample IDs (limit to requested number)
    sample_ids = list(graph_pedia.keys())[:num_samples]
    
    for sid in sample_ids:
        graph_data = graph_pedia[sid]
        g = graph_data["graph"]
        
        # Extract basic graph info
        num_nodes = g.num_nodes()
        num_edges = g.num_edges()
        
        # Check if this is a bridge-based graph
        is_bridge_graph = "num_original_tokens" in graph_data
        
        print(f"\n{'='*50}")
        print(f"GRAPH {sid} VISUALIZATION")
        print(f"{'='*50}")
        
        if is_bridge_graph:
            num_tokens = graph_data["num_original_tokens"]
            num_bridges = num_nodes - num_tokens
            print(f"Type: Bridge-based graph")
            print(f"Nodes: {num_nodes} ({num_tokens} tokens + {num_bridges} bridges)")
        else:
            print(f"Type: Standard graph")
            print(f"Nodes: {num_nodes}")
        
        print(f"Edges: {num_edges}")
        
        # Get edge information
        edge_src, edge_dst = g.edges()
        
        # Analyze edge types if available
        if "edges" in graph_data:
            edge_types = [e[2] for e in graph_data["edges"]]
            
            # Count relation types
            rel_counts = {}
            for rel in edge_types:
                if rel not in rel_counts:
                    rel_counts[rel] = 0
                rel_counts[rel] += 1
            
            print("\nEDGE TYPE DISTRIBUTION:")
            for rel, count in rel_counts.items():
                print(f"  {rel}: {count} edges")
        
        # Visualize bridge nodes if this is a bridge-based graph
        if is_bridge_graph and "bridge_nodes" in graph_data:
            bridge_nodes = graph_data["bridge_nodes"]
            print(f"\nBRIDGE NODES ({len(bridge_nodes)}):")
            
            # Show details for up to 3 bridge nodes
            for i, bridge_id in enumerate(bridge_nodes[:3]):
                print(f"\nBridge {i+1} (Node ID: {bridge_id}):")
                
                # Find incoming edges (token → bridge)
                incoming = []
                for s, d in zip(edge_src.tolist(), edge_dst.tolist()):
                    if d == bridge_id and s < graph_data["num_original_tokens"]:
                        incoming.append(s)
                
                # Find outgoing edges (bridge → token)
                outgoing = []
                for s, d in zip(edge_src.tolist(), edge_dst.tolist()):
                    if s == bridge_id and d < graph_data["num_original_tokens"]:
                        outgoing.append(d)
                
                # Calculate edge reduction
                original_edges = len(incoming) * len(outgoing)
                bridge_edges = len(incoming) + len(outgoing)
                reduction = 100 - int(bridge_edges/max(1, original_edges)*100)
                
                print(f"  Connections: {len(incoming)} in → BRIDGE → {len(outgoing)} out")
                print(f"  Edge reduction: {original_edges} → {bridge_edges} ({reduction}% fewer edges)")
                
                # Show connected tokens
                if "features" in graph_data:
                    features = graph_data["features"].tolist()
                    
                    if incoming:
                        in_tokens = [tokenizer.decode([features[idx]]) for idx in sorted(incoming)[:5]]
                        print(f"  From tokens: {' '.join(in_tokens)}...")
                    
                    if outgoing:
                        out_tokens = [tokenizer.decode([features[idx]]) for idx in sorted(outgoing)[:5]]
                        print(f"  To tokens: {' '.join(out_tokens)}...")
        
        # Analyze node connectivity
        degrees = g.in_degrees().tolist()
        max_degree = max(degrees)
        avg_degree = sum(degrees) / len(degrees)
        
        print("\nCONNECTIVITY STATS:")
        print(f"  Average node degree: {avg_degree:.2f}")
        print(f"  Maximum node degree: {max_degree}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize bridge-based graphs from binary file")
    parser.add_argument("--bin_file", type=str, default="./graph_pedia_discourse_bridge.bin", 
                        help="Path to the binary graph file")
    parser.add_argument("--num_samples", type=int, default=3,
                        help="Number of graph samples to visualize")
    
    args = parser.parse_args()
    visualize_bridge_graphs(args.bin_file, args.num_samples)