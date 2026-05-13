import pickle

output_lines = []

# Load the graph_pedia_discourse.bin file
with open("graph_pedia_discourse.bin", "rb") as fh:
    graph_pedia = pickle.load(fh)

output_lines.append(f"Loaded {len(graph_pedia)} graphs.\n")

# Print the first 3 graphs in a readable format
for sid in list(graph_pedia.keys())[:3]:
    gdict = graph_pedia[sid]
    output_lines.append(f"\n--- Graph {sid} ---")
    output_lines.append(f"Nodes: {gdict['graph'].num_nodes()}")
    output_lines.append(f"Edges: {gdict['graph'].num_edges()}")
    output_lines.append(f"Edge list: {gdict['edges']}")
    output_lines.append(f"Features shape: {gdict['features'].shape}")
    output_lines.append(f"Features (first 10): {gdict['features'][:10].tolist()}")

# Write results to a file
with open("graph_bin_readable.txt", "w", encoding="utf-8") as fout:
    fout.write("\n".join(output_lines))