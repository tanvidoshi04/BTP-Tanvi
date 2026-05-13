import pickle

output_lines = []

with open("graph_pedia_discourse_v2.bin", "rb") as fh:
    graph_pedia = pickle.load(fh)

output_lines.append(f"Loaded {len(graph_pedia)} graphs.\n")

for sid in list(graph_pedia.keys())[:3]:
    gdict = graph_pedia[sid]
    output_lines.append(f"\n--- Graph {sid} ---")
    output_lines.append(f"Nodes: {gdict['graph'].num_nodes()}")
    output_lines.append(f"Edges: {gdict['graph'].num_edges()}")
    output_lines.append(f"Edge list: {gdict['edges']}")
    output_lines.append(f"Features shape: {gdict['features'].shape}")
    output_lines.append(f"Features (first 100): {gdict['features'][:100].tolist()}")
    # Print hierarchical info if present
    if 'parent' in gdict['graph'].ndata:
        output_lines.append(f"Parent indices (first 100): {gdict['graph'].ndata['parent'][:100].tolist()}")
    if 'depth' in gdict['graph'].ndata:
        output_lines.append(f"Depths (first 100): {gdict['graph'].ndata['depth'][:100].tolist()}")

with open("graph_bin_v2_readable.txt", "w", encoding="utf-8") as fout:
    fout.write("\n".join(output_lines))