import re
import string

# def generate_anl_end_to_end(text, components, relations, entities) -> str:
#     # Add IDs to components
#     index_counter = 0
#     for component in components:
#         component['id'] = index_counter
#         index_counter += 1

#     # Sort components by their start index
#     sorted_components = sorted(components, key=lambda x: x['start'])

#     # Create a dictionary to track which component has which relations
#     relation_dict = {}
#     for relation in relations:
#         relation_type = relation['type']
#         head = relation['head']
#         tail = relation['tail']
#         if head not in relation_dict:
#             relation_dict[head] = []
#         relation_dict[head].append((relation_type, tail))

#     # Generate the formatted output
#     formatted_output = ""
#     prev_end = 0  # Track the end of the previous span

#     for comp in sorted_components:
#         comp_index, comp_type, comp_start, comp_end = comp['id'], comp['type'], comp['start'], comp['end']

#         # Add text before the component span
#         formatted_output += text[prev_end:comp_start]

#         component_text = text[comp_start:comp_end]
#         formatted_output += f"[ {component_text} | {comp_type} "

#         # Add relations if any
#         if comp_index in relation_dict:
#             for relation_type, tail in relation_dict[comp_index]:
#                 tail_component = next(filter(lambda x: x['id'] == tail, components))
#                 tail_text = text[tail_component['start']:tail_component['end']]
#                 formatted_output += f"| {relation_type.capitalize()} = {tail_text} "

#         formatted_output += "]"
#         prev_end = comp_end

#     # Add any remaining text after the last component
#     formatted_output += text[prev_end:]

#     target_output = " ".join(formatted_output.split())  # Remove extra spaces

#     # ADD OUTCOMES ENTITIES
#     outcome_entities = [entity for item in entities if item['type'] == 'outcome' for entity in item['entity']]
#     outcome_string = ', '.join(outcome_entities)
#     outcomes = f"Outcomes: (({outcome_string}))"

#     target_output = f"{target_output}\n{outcomes}"

#     print (target_output)
#     print ("\n")
#     return target_output


def tanl_end_to_end(text, components, relations) -> str:
    # Add IDs to components
    index_counter = 0
    for component in components:
        component['id'] = index_counter
        index_counter += 1

    # Sort components by their start index
    sorted_components = sorted(components, key=lambda x: x['start'])

    # Create a dictionary to track which component has which relations
    relation_dict = {}
    for relation in relations:
        relation_type = relation['type']
        head = relation['head']
        tail = relation['tail']
        if head not in relation_dict:
            relation_dict[head] = []
        relation_dict[head].append((relation_type, tail))

    # Generate the formatted output
    formatted_output = ""
    prev_end = 0  # Track the end of the previous span

    for comp in sorted_components:
        comp_index, comp_type, comp_start, comp_end = comp['id'], comp['type'], comp['start'], comp['end']

        # Add text before the component span
        formatted_output += text[prev_end:comp_start]

        component_text = text[comp_start:comp_end]
        formatted_output += f"[ {component_text} | {comp_type} "

        # Add relations if any
        if comp_index in relation_dict:
            for relation_type, tail in relation_dict[comp_index]:
                tail_component = next(filter(lambda x: x['id'] == tail, components))
                tail_text = text[tail_component['start']:tail_component['end']]
                formatted_output += f"| {relation_type.capitalize()} = {tail_text} "

        formatted_output += "]"
        prev_end = comp_end

    # Add any remaining text after the last component
    formatted_output += text[prev_end:]

    target_output = " ".join(formatted_output.split())  # Remove extra spaces

    return target_output

def anl_input(text, components) -> str:

    index_counter = 0
    for component in components:
        component['id'] = index_counter
        index_counter += 1

    # Sort components by their start index
    sorted_components = sorted(components, key=lambda x: x['start'])

    # Generate the formatted input
    formatted_input = ""
    prev_end = 0  # Track the end of the previous span

    for comp in sorted_components:
        comp_start, comp_end = comp['start'], comp['end']

        # Add text before the component span
        formatted_input += text[prev_end:comp_start]

        component_text = text[comp_start:comp_end]
        formatted_input += f"[ {component_text} "

        formatted_input += "]"
        prev_end = comp_end

    # Add any remaining text after the last component
    formatted_input += text[prev_end:]

    target_input = " ".join(formatted_input.split())  # Remove extra spaces

    # print (target_input)
    return target_input


def generate_anl_end_to_end(text, components, relations) -> str:
    # Add IDs to components
    index_counter = 0
    for component in components:
        component['id'] = index_counter
        index_counter += 1

    # Sort components by their start index
    sorted_components = sorted(components, key=lambda x: x['start'])

    # Create a dictionary to track which component has which relations
    relation_dict = {}
    for relation in relations:
        relation_type = relation['type']
        head = relation['head']
        tail = relation['tail']
        if head not in relation_dict:
            relation_dict[head] = []
        relation_dict[head].append((relation_type, tail))

    # Generate the formatted output
    formatted_output = ""
    prev_end = 0  # Track the end of the previous span

    for comp in sorted_components:
        comp_index, comp_type, comp_start, comp_end = comp['id'], comp['type'], comp['start'], comp['end']

        # Add text before the component span
        formatted_output += text[prev_end:comp_start]

        component_text = text[comp_start:comp_end]
        formatted_output += f"[ {component_text} | {comp_type} "

        # Add relations if any
        if comp_index in relation_dict:
            for relation_type, tail in relation_dict[comp_index]:
                tail_component = next(filter(lambda x: x['id'] == tail, components))
                tail_text = text[tail_component['start']:tail_component['end']]
                formatted_output += f"{relation_type} | {tail_text} "

        formatted_output += "]"
        prev_end = comp_end

    # Add any remaining text after the last component
    formatted_output += text[prev_end:]

    target_output = " ".join(formatted_output.split())  # Remove extra spaces

    # print (f"Target ANL: {target_output}\n")

    return target_output

def generate_anl_end_to_end_v2(text: str,
                               components: list,
                               relations: list) -> str:
    """
    Args
    ----
    text        : full essay string
    components  : [{start, end, type}, ...]
    relations   : [{head, tail, type}, ...]  # head & tail are numeric indices
    Returns
    -------
    string in the format:
        [ span | Type | ID | RelType = ID ... ] …
    """

    # ---- 1. number the components per TYPE --------------
    prefix_map = {"Claim": "C",
                  "MajorClaim": "MC",
                  "Premise": "P"}
    counters = {p: 0 for p in prefix_map.values()}

    for idx, comp in enumerate(components):
        comp["idx"] = idx                       # numeric index (head / tail ref)
        p = prefix_map.get(comp["type"], comp["type"][0].upper())
        counters[p] += 1
        comp["uid"] = f"{p}{counters[p]}"

    # ---- 2. relation lookup -----------------------------
    rel_dict = {}
    for rel in relations:          # {'head': int, 'tail': int, 'type': str}
        rel_dict.setdefault(rel["head"], []).append(rel)

    # ---- 3. compose output ------------------------------
    out, prev_end = [], 0
    for comp in sorted(components, key=lambda c: c["start"]):

        # text before this component
        out.append(text[prev_end:comp["start"]])

        # core fields
        span_txt = text[comp["start"]:comp["end"]]
        buf = [f"[ {span_txt} ", f"| {comp['type']} ", f"| {comp['uid']} "]

        # add any relations that originate from this component
        for r in rel_dict.get(comp["idx"], []):
            tail_uid = components[r["tail"]]["uid"]
            rel_name = r["type"].title()          # “supports” ➜ “Supports”
            buf.append(f"| {rel_name} = {tail_uid} ")

        buf.append("]")
        out.append("".join(buf))

        prev_end = comp["end"]

    out.append(text[prev_end:])                   # trailing text
    return " ".join("".join(out).split())         # squeeze whitespace


def prepare_data(dataset):
    input_sentences = []
    target_sentences = []

    for example in dataset:
        input_sen = example["paragraph"]
        # input_sen = anl_input(example["paragraph"], example["components"])
        target_sen = new_tanl_output(example["paragraph"], example["components"], example["relations"])
        # print (f"True:{target_sen}\nPred:{target_sen}\n{'-'*80}\n")

        input_sentences.append(input_sen)
        target_sentences.append(target_sen)

    return input_sentences, target_sentences


# # Post-processing the anl structure------------------------------------------------------------

# def decode_anl(formatted_text):

#     formatted_text = re.sub(r'\](\W)', r'] \1', formatted_text)

#     comp_pattern = re.compile(r'\[(.*?)\|(.*?)\]')
    
#     # Find all matches of the component pattern in the formatted text
#     matches = comp_pattern.findall(formatted_text)
    
#     components = []
#     relations = []

#     for match in matches:
#         comp_str = match[0].strip()  # Text inside the brackets
#         comp_type_relations = match[1].strip().split('|')  # Type and relations

#         comp_type = comp_type_relations[0].strip()
#         if (len(comp_type.split(" ")) > 1):
#             comp_type = comp_type.split(" ")[0]
            
#         comp_relations = [rel.strip() for rel in comp_type_relations[1:]]

#         # Store the component details
#         components.append({
#             'span': comp_str,
#             'type': comp_type,
#             'relations': comp_relations
#         })

#     # Create relations based on extracted components and relations
#     for component in components:
#         for rel in component['relations']:
#             rel_match = re.match(r'(\w+)\s*=\s*(.*)', rel)
#             if rel_match:
#                 rel_type = rel_match.group(1).strip()
#                 rel_target_span = rel_match.group(2).strip()
                
#                 # Find the target component by span
#                 target_component = next((comp for comp in components if comp['span'] == rel_target_span), None)
#                 if target_component:
#                     relations.append((
#                         (component['span'], component['type']),
#                         rel_type,
#                         (target_component['span'], target_component['type'])
#                     ))

#     component_tuples = [(comp['type'], comp['span']) for comp in components]

#     # print("Extracted components:", component_tuples)
#     # print("Extracted relations:", relations)
#     return component_tuples, relations


def decode_anl(formatted_text):
    formatted_text = re.sub(r'\](\W)', r'] \1', formatted_text)

    comp_pattern = re.compile(r'\[(.*?)\|(.*?)\]')
    
    # Find all matches of the component pattern in the formatted text
    matches = comp_pattern.findall(formatted_text)
    
    components = []
    relations = []

    for match in matches:
        comp_str = match[0].strip()  # Text inside the brackets
        comp_type_relations = match[1].strip().split(' ')  # Type and relations

        comp_type = comp_type_relations[0].strip()
        comp_relations = [" ".join([rel.strip() for rel in comp_type_relations[1:]])]

        # print (comp_relations)

        # Store the component details
        components.append({
            'span': comp_str,
            'type': comp_type,
            'relations': comp_relations
        })

    # Create relations based on extracted components and relations
    for component in components:
        for rel in component['relations']:
            rel_match = re.match(r'(\w+)\s*\|\s*(.*)', rel)
            if rel_match:
                rel_type = rel_match.group(1).strip()
                rel_target_span = rel_match.group(2).strip()
                
                # Find the target component by span
                target_component = next((comp for comp in components if comp['span'] == rel_target_span), None)
                if target_component:
                    relations.append((
                        (component['span'], component['type']),
                        rel_type,
                        (target_component['span'], target_component['type'])
                    ))

    component_tuples = [(comp['type'], comp['span']) for comp in components]

    # print("Extracted components:", component_tuples)
    # print("Extracted relations:", relations)
    return component_tuples, relations

def decode_tanl(formatted_text):

    formatted_text = re.sub(r'\](\W)', r'] \1', formatted_text)

    comp_pattern = re.compile(r'\[(.*?)\|(.*?)\]')
    
    # Find all matches of the component pattern in the formatted text
    matches = comp_pattern.findall(formatted_text)
    
    components = []
    relations = []

    for match in matches:
        comp_str = match[0].strip()  # Text inside the brackets
        comp_type_relations = match[1].strip().split('|')  # Type and relations

        comp_type = comp_type_relations[0].strip()
        if (len(comp_type.split(" ")) > 1):
            comp_type = comp_type.split(" ")[0]
            
        comp_relations = [rel.strip() for rel in comp_type_relations[1:]]

        # Store the component details
        components.append({
            'span': comp_str,
            'type': comp_type,
            'relations': comp_relations
        })

    # Create relations based on extracted components and relations
    for component in components:
        for rel in component['relations']:
            rel_match = re.match(r'(\w+)\s*=\s*(.*)', rel)
            if rel_match:
                rel_type = rel_match.group(1).strip()
                rel_target_span = rel_match.group(2).strip()
                
                # Find the target component by span
                target_component = next((comp for comp in components if comp['span'] == rel_target_span), None)
                if target_component:
                    relations.append((
                        (component['span'], component['type']),
                        rel_type,
                        (target_component['span'], target_component['type'])
                    ))

    component_tuples = [(comp['type'], comp['span']) for comp in components]

    # print("Extracted components:", component_tuples)
    # print("Extracted relations:", relations)
    return component_tuples, relations

# def decode_tanl_v2(formatted_text):
#     """
#     Decodes TANL format produced by generate_tanl_target:
#         [ span | Type ]                          — component only
#         [ span | Type relword | target_span ]    — component + relation
    
#     Where relword is like 'supports', 'attacks', etc.
    
#     Returns:
#         component_tuples: list of (type, span)
#         relation_tuples:  list of ((src_span, src_type), rel_type, (tgt_span, tgt_type))
#     """
#     import re

#     formatted_text = re.sub(r'\](\W)', r'] \1', formatted_text)

#     # Match everything inside [ ... ]
#     bracket_pattern = re.compile(r'\[\s*(.*?)\s*\]')
#     matches = bracket_pattern.findall(formatted_text)

#     components = []  # list of {'span': str, 'type': str}
#     raw_relations = []  # list of (src_span, src_type, rel_word, tgt_span)

#     for match in matches:
#         # Split by '|'
#         parts = [p.strip() for p in match.split('|')]

#         if len(parts) < 2:
#             # Malformed bracket, skip
#             continue

#         span_text = parts[0].strip()

#         if len(parts) == 2:
#             # Format: [ span | Type ]
#             comp_type = parts[1].strip()
#             # Handle case where type might have extra words (shouldn't, but defensive)
#             comp_type = comp_type.split()[0] if comp_type else ""
#             components.append({'span': span_text, 'type': comp_type})

#         elif len(parts) == 3:
#             # Format: [ span | Type relword | target_span ]
#             type_and_rel = parts[1].strip()
#             target_span = parts[2].strip()

#             # Split "Type relword" into type and relation
#             type_rel_parts = type_and_rel.split()
#             if len(type_rel_parts) >= 2:
#                 comp_type = type_rel_parts[0]
#                 rel_word = " ".join(type_rel_parts[1:])  # e.g., "supports"
#             else:
#                 comp_type = type_and_rel
#                 rel_word = None

#             components.append({'span': span_text, 'type': comp_type})

#             if rel_word and target_span:
#                 raw_relations.append((span_text, comp_type, rel_word, target_span))

#     # Build component tuples
#     component_tuples = [(comp['type'], comp['span']) for comp in components]

#     # Resolve relations — find target component by matching span text
#     relation_tuples = []
#     for src_span, src_type, rel_word, tgt_span in raw_relations:
#         # Find target component
#         tgt_component = None
#         for comp in components:
#             if comp['span'] == tgt_span:
#                 tgt_component = comp
#                 break

#         # If exact match fails, try fuzzy substring match
#         if tgt_component is None:
#             for comp in components:
#                 if comp['span'] in tgt_span or tgt_span in comp['span']:
#                     tgt_component = comp
#                     break

#         if tgt_component is not None:
#             relation_tuples.append((
#                 (src_span, src_type),
#                 rel_word,
#                 (tgt_component['span'], tgt_component['type'])
#             ))

#     return component_tuples, relation_tuples


def decode_tanl_v2(formatted_text):
    import re

    def norm(s: str) -> str:
        s = s.lower().strip()
        s = re.sub(r"\s+", " ", s)
        return s

    def canon_comp_type(t: str) -> str:
        x = t.strip().lower()
        if x in {"premises", "premising", "premis", "premize", "premisa", "prem", "premised"}:
            return "Premise"
        if x == "majorclaim":
            return "MajorClaim"
        if x == "majorclaims":
            return "MajorClaim"
        if x == "claims":
            return "Claim"
        return t.strip()

    def canon_rel(r: str) -> str:
        x = r.strip().lower()
        if x in {"support", "supports"}:
            return "supports"
        if x in {"attack", "attacks"}:
            return "attacks"
        return x

    bracket_pat = re.compile(r"\[\s*(.*?)\s*\]")
    chunks = bracket_pat.findall(formatted_text)

    components = []
    raw_relations = []  # (src_span, src_type, rel, tgt_text)

    for chunk in chunks:
        parts = [p.strip() for p in chunk.split("|")]
        if len(parts) < 2:
            continue

        src_span = parts[0]
        type_rel = parts[1].split()
        if not type_rel:
            continue

        src_type = canon_comp_type(type_rel[0])
        components.append((src_type, src_span))

        # relation form: [ src | Type relation | target ]
        if len(parts) >= 3:
            rel = canon_rel(" ".join(type_rel[1:])) if len(type_rel) > 1 else ""
            tgt_text = parts[2].strip()
            if rel and tgt_text:
                raw_relations.append((src_span, src_type, rel, tgt_text))

    # lookup decoded components by normalized span
    comp_by_norm_span = {}
    for ctype, cspan in components:
        comp_by_norm_span[norm(cspan)] = (cspan, ctype)

    relations = []
    for src_span, src_type, rel, tgt_text in raw_relations:
        tgt = comp_by_norm_span.get(norm(tgt_text))
        if tgt is None:
            continue  # drop relation if target component is missing
        relations.append(((src_span, src_type), rel, (tgt[0], tgt[1])))

        # deduplicate
    relations = list(dict.fromkeys(relations))
    return components, relations


def decode_tanl_v3(formatted_text):
    import re

    def norm(s: str) -> str:
        s = s.lower().strip()
        s = re.sub(r"\s+", " ", s)
        return s

    def canon_comp_type(t: str) -> str:
        x = t.strip().lower()
        if x in {"premise", "premises", "premising", "premis", "premize", "premisa", "prem", "premised"}:
            return "Premise"
        if x in {"majorclaim", "majorclaims"}:
            return "MajorClaim"
        if x in {"claim", "claims"}:
            return "Claim"
        return t.strip()

    def canon_rel(r: str) -> str:
        x = r.strip().lower()
        if x in {"support", "supports"}:
            return "supports"
        if x in {"attack", "attacks"}:
            return "attacks"
        return x

    formatted_text = re.sub(r'\](\W)', r'] \1', formatted_text)

    # parse every bracket block
    bracket_pattern = re.compile(r'\[\s*(.*?)\s*\]')
    matches = bracket_pattern.findall(formatted_text)

    components = []
    relation_tuples = []

    # ---------- pass 1: extract components + raw relation strings ----------
    for chunk in matches:
        parts = [p.strip() for p in chunk.split('|')]
        if len(parts) < 2:
            continue

        comp_span = parts[0]
        type_field = parts[1]
        type_tokens = type_field.split()
        if not type_tokens:
            continue

        comp_type = canon_comp_type(type_tokens[0])
        comp_relations = []

        # style A: [ span | Type | rel = target | rel = target ... ]
        if len(parts) >= 3 and any("=" in p for p in parts[2:]):
            for p in parts[2:]:
                if "=" in p:
                    comp_relations.append(p.strip())

        # style B: [ span | Type relword | target ]
        elif len(parts) >= 3:
            rel_word = canon_rel(" ".join(type_tokens[1:])) if len(type_tokens) > 1 else ""
            tgt_span = parts[2].strip()
            if rel_word and tgt_span:
                comp_relations.append(f"{rel_word} = {tgt_span}")

        components.append({
            "span": comp_span,
            "type": comp_type,
            "relations": comp_relations
        })

    # build lookup by normalized span (first occurrence wins)
    comp_by_norm_span = {}
    for comp in components:
        key = norm(comp["span"])
        if key not in comp_by_norm_span:
            comp_by_norm_span[key] = comp

    # ---------- pass 2: resolve relation targets ----------
    for comp in components:
        for rel in comp["relations"]:
            rel_match = re.match(r'([A-Za-z]+)\s*=\s*(.*)', rel)
            if not rel_match:
                continue

            rel_type = canon_rel(rel_match.group(1).strip())
            rel_target_span = rel_match.group(2).strip()

            target_component = comp_by_norm_span.get(norm(rel_target_span))

            # IMPORTANT: drop relation if target component doesn't exist
            if not target_component:
                continue

            relation_tuples.append((
                (comp["span"], comp["type"]),
                rel_type,
                (target_component["span"], target_component["type"])
            ))

    component_tuples = [(comp["type"], comp["span"]) for comp in components]

    # deduplicate, preserve order
    relation_tuples = list(dict.fromkeys(relation_tuples))

    return component_tuples, relation_tuples

def decode_tanl_v3_loose(formatted_text):
    import re

    def norm(s: str) -> str:
        s = s.lower().strip()
        s = re.sub(r"\s+", " ", s)
        return s

    def canon_comp_type(t: str) -> str:
        x = t.strip().lower()
        if x in {"premise", "premises", "premising", "premis", "premize", "premisa", "prem", "premised"}:
            return "Premise"
        if x in {"majorclaim", "majorclaims"}:
            return "MajorClaim"
        if x in {"claim", "claims"}:
            return "Claim"
        return t.strip()

    def canon_rel(r: str) -> str:
        x = r.strip().lower()
        if x in {"support", "supports"}:
            return "supports"
        if x in {"attack", "attacks"}:
            return "attacks"
        return x

    def token_set(s: str):
        return set(re.findall(r"[a-z0-9]+", norm(s)))

    def jaccard(a: set, b: set) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def resolve_target_loose(tgt_text: str, components):
        tgt_n = norm(tgt_text)

        # 1) exact normalized match
        for c in components:
            if norm(c["span"]) == tgt_n:
                return c

        # 2) substring match
        for c in components:
            c_n = norm(c["span"])
            if tgt_n in c_n or c_n in tgt_n:
                return c

        # 3) best token-overlap match
        tgt_tokens = token_set(tgt_text)
        best = None
        best_score = 0.0
        for c in components:
            score = jaccard(tgt_tokens, token_set(c["span"]))
            if score > best_score:
                best_score = score
                best = c

        # tune threshold as needed (0.45 to 0.6 usually works)
        return best if best_score >= 0.5 else None

    formatted_text = re.sub(r"\](\W)", r"] \1", formatted_text)

    bracket_pattern = re.compile(r"\[\s*(.*?)\s*\]")
    matches = bracket_pattern.findall(formatted_text)

    components = []
    relation_tuples = []

    # pass 1: extract components + raw relations
    for chunk in matches:
        parts = [p.strip() for p in chunk.split("|")]
        if len(parts) < 2:
            continue

        comp_span = parts[0]
        type_tokens = parts[1].split()
        if not type_tokens:
            continue

        comp_type = canon_comp_type(type_tokens[0])
        comp_relations = []

        # style A: [ span | Type | Rel = target | ... ]
        if len(parts) >= 3 and any("=" in p for p in parts[2:]):
            for p in parts[2:]:
                if "=" in p:
                    comp_relations.append(p.strip())

        # style B: [ span | Type rel | target ]
        elif len(parts) >= 3:
            rel_word = canon_rel(" ".join(type_tokens[1:])) if len(type_tokens) > 1 else ""
            tgt_span = parts[2].strip()
            if rel_word and tgt_span:
                comp_relations.append(f"{rel_word} = {tgt_span}")

        components.append({
            "span": comp_span,
            "type": comp_type,
            "relations": comp_relations
        })

    # pass 2: resolve targets (loose)
    for comp in components:
        for rel in comp["relations"]:
            m = re.match(r"([A-Za-z]+)\s*=\s*(.*)", rel)
            if not m:
                continue

            rel_type = canon_rel(m.group(1).strip())
            rel_target_span = m.group(2).strip()

            target_component = resolve_target_loose(rel_target_span, components)

            # no UNK: still drop if unresolved
            if not target_component:
                continue

            relation_tuples.append((
                (comp["span"], comp["type"]),
                rel_type,
                (target_component["span"], target_component["type"])
            ))

    component_tuples = [(c["type"], c["span"]) for c in components]
    relation_tuples = list(dict.fromkeys(relation_tuples))
    return component_tuples, relation_tuples

# def new_anl_output(text, components, relations) -> str:
#     # Add IDs to components
#     index_counter = 0
#     for component in components:
#         component['id'] = index_counter
#         index_counter += 1

#     # Sort components by their start index
#     sorted_components = sorted(components, key=lambda x: x['start'])

#     # Create a dictionary to track which component has which relations
#     relation_dict = {}
#     for relation in relations:
#         relation_type = relation['type']
#         head = relation['head']
#         tail = relation['tail']
#         if head not in relation_dict:
#             relation_dict[head] = []
#         relation_dict[head].append((relation_type, tail))

#     # Generate the formatted output
#     formatted_output = ""
#     prev_end = 0  # Track the end of the previous span

#     for comp in sorted_components:
#         comp_index, comp_type, comp_start, comp_end = comp['id'], comp['type'], comp['start'], comp['end']

#         # Add text before the component span
#         before_text = text[prev_end:comp_start]
#         # Add space separation for ALL punctuation in the text before component
#         # Escape punctuation for regex and add spaces around them
#         punct_pattern = f"([{re.escape(string.punctuation)}])"
#         before_text = re.sub(punct_pattern, r' \1 ', before_text)
#         formatted_output += before_text

#         component_text = text[comp_start:comp_end]
        
#         # Add space separation for ALL punctuation inside component text as well
#         punct_pattern = f"([{re.escape(string.punctuation)}])"
#         component_text = re.sub(punct_pattern, r' \1 ', component_text)
#         # Clean up extra spaces within the component
#         component_text = re.sub(r'\s+', ' ', component_text).strip()
        
#         formatted_output += f"[ {component_text} | {comp_type} "

#         # Add relations if any
#         if comp_index in relation_dict:
#             for relation_type, tail in relation_dict[comp_index]:
#                 tail_component = next(filter(lambda x: x['id'] == tail, components))
#                 tail_text = text[tail_component['start']:tail_component['end']]
#                 # Add space separation for ALL punctuation in tail text as well
#                 punct_pattern = f"([{re.escape(string.punctuation)}])"
#                 tail_text = re.sub(punct_pattern, r' \1 ', tail_text)
#                 tail_text = re.sub(r'\s+', ' ', tail_text).strip()
#                 formatted_output += f"{relation_type} | {tail_text} "

#         formatted_output += "]"
        
#         prev_end = comp_end

#     # Add any remaining text after the last component
#     remaining_text = text[prev_end:]
#     # Add space separation for ALL punctuation in remaining text
#     punct_pattern = f"([{re.escape(string.punctuation)}])"
#     remaining_text = re.sub(punct_pattern, r' \1 ', remaining_text)
#     formatted_output += remaining_text

#     # Clean up multiple spaces and ensure proper spacing
#     target_output = re.sub(r'\s+', ' ', formatted_output).strip()

#     print (f"Target ANL: {target_output}\n")

#     return target_output

def new_tanl_output(text, components, relations) -> str:
    # Add IDs to components
    index_counter = 0
    for component in components:
        component['id'] = index_counter
        index_counter += 1

    # Sort components by their start index
    sorted_components = sorted(components, key=lambda x: x['start'])

    # Create a dictionary to track which component has which relations
    relation_dict = {}
    for relation in relations:
        relation_type = relation['type']
        head = relation['head']
        tail = relation['tail']
        if head not in relation_dict:
            relation_dict[head] = []
        relation_dict[head].append((relation_type, tail))

    # Generate the formatted output
    formatted_output = ""
    prev_end = 0  # Track the end of the previous span

    for comp in sorted_components:
        comp_index, comp_type, comp_start, comp_end = comp['id'], comp['type'], comp['start'], comp['end']

        # Add text before the component span
        before_text = text[prev_end:comp_start]
        # Add space separation for ALL punctuation in the text before component
        # Escape punctuation for regex and add spaces around them
        punct_pattern = f"([{re.escape(string.punctuation)}])"
        before_text = re.sub(punct_pattern, r' \1 ', before_text)
        formatted_output += before_text

        component_text = text[comp_start:comp_end]
        
        # Add space separation for ALL punctuation inside component text as well
        punct_pattern = f"([{re.escape(string.punctuation)}])"
        component_text = re.sub(punct_pattern, r' \1 ', component_text)
        # Clean up extra spaces within the component
        component_text = re.sub(r'\s+', ' ', component_text).strip()
        
        formatted_output += f"[ {component_text} | {comp_type} "

        # Add relations if any
        if comp_index in relation_dict:
            for relation_type, tail in relation_dict[comp_index]:
                tail_component = next(filter(lambda x: x['id'] == tail, components))
                tail_text = text[tail_component['start']:tail_component['end']]
                # Add space separation for ALL punctuation in tail text as well
                punct_pattern = f"([{re.escape(string.punctuation)}])"
                tail_text = re.sub(punct_pattern, r' \1 ', tail_text)
                tail_text = re.sub(r'\s+', ' ', tail_text).strip()
                formatted_output += f"| {relation_type.capitalize()} = {tail_text} "

        formatted_output += "]"
        
        prev_end = comp_end

    # Add any remaining text after the last component
    remaining_text = text[prev_end:]
    # Add space separation for ALL punctuation in remaining text
    punct_pattern = f"([{re.escape(string.punctuation)}])"
    remaining_text = re.sub(punct_pattern, r' \1 ', remaining_text)
    formatted_output += remaining_text

    # Clean up multiple spaces and ensure proper spacing
    target_output = re.sub(r'\s+', ' ', formatted_output).strip()
    print (f"Target TANL: {target_output}\n")

    return target_output