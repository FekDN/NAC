# Copyright (c) 2026 Dmitry Feklin (FeklinDN@gmail.com) GNU General Public License v3.0
#
# NAC Sequence Miner with Automatic Instance Indexing (e.g. add[0], add[1]):
# 1. Linear N-Grams
# 2. Strict Closed Chains with Indexed Nodes
# 3. Hierarchical Graph Compression (Super-Blocks)
# 4. Complex Repeating Subgraphs (Exact Topology + Constants Extraction)
# 5. Training Graph Subgraphs with [trainX] cross-references

import sys
import struct
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Set, Optional

try:
    from NAC_kernels import NAC_OPS
except ImportError:
    NAC_OPS = {}

class NacMiner:
    CODE_TO_CATEGORY = {
        'Q': 'offset', 'K': 'offset', 'V': 'offset', 'M': 'offset', 'B': 'offset',
        'W': 'offset', 'T': 'offset', 'P': 'offset', 'S': 'const', 'A': 'const',
        'f': 'const', 'i': 'const', 'b': 'const', 's': 'const', 'c': 'const',
    }

    def __init__(self, nac_path: str):
        self.nac_path = nac_path
        self.id_to_canonical = {2: "<INPUT>", 3: "<OUTPUT>", 6: "<CONTROL_FLOW>", 7: "<CONVERGENCE>"}
        self.id_to_canonical.update(NAC_OPS)
        self.permutations = {}
        
        self.parsed_nodes_ops = []
        self.parsed_nodes_trng = []
        self.parsed_nodes = []
        
        self.constants = {}
        self.op_names = {}      
        self.adj_out = {}       
        self.adj_in = {}
        
        self.ops_tags = defaultdict(list)
        self.trng_tags = defaultdict(list)
        self.active_tags = defaultdict(list)

    def _read_ops_section(self, f, n_out) -> List[Dict]:
        nodes = []
        n_ops = struct.unpack('<I', f.read(4))[0]
        for _ in range(n_ops):
            A, B = struct.unpack('<BB', f.read(2))
            C, D = [], []
            op_name = self.id_to_canonical.get(A)
            
            if A < 10:
                # Извлекаем корректные длины аргументов для системных операций OPS и TRNG
                if op_name == "<INPUT>":
                    nC, nD = (2 if B in (1, 2, 3, 4, 5) else 0), 0
                elif op_name == "<OUTPUT>":
                    if B == 3: nC, nD = 2, 2      # fused_sgd_step
                    elif B == 4: nC, nD = 0, 1    # return_trng
                    else: nC, nD = n_out + 1, n_out
                elif op_name == "<CONTROL_FLOW>": nC, nD = 3, 1
                elif op_name == "<CONVERGENCE>": nC, nD = -1, 1
                else: nC, nD = 0, 0

                if op_name == "<CONVERGENCE>":
                    nc, = struct.unpack('<h', f.read(2))
                    if nc > 0:
                        C = [nc] + list(struct.unpack(f'<{nc}h', f.read(nc * 2)))
                    else:
                        C = [nc]
                elif nC > 0: 
                    C = list(struct.unpack(f'<{nC}h', f.read(nC * 2)))
                    
                if nD > 0: 
                    D = list(struct.unpack(f'<{nD}h', f.read(nD * 2)))
            else:
                perm = self.permutations.get(B)
                _is_getitem = op_name in ("getitem", "operator.getitem", "aten.select.int")
                
                if perm or _is_getitem:
                    num_consts_in_perm = (sum(1 for p in perm if self.CODE_TO_CATEGORY.get(p) == 'const') if perm else 1)
                    if num_consts_in_perm > 0:
                        try:
                            nc, = struct.unpack('<h', f.read(2))
                            if nc > 0: C = list(struct.unpack(f'<{nc}h', f.read(nc * 2)))
                        except struct.error: C = []
                    
                    nD = len(perm) if perm else 1
                    if nD > 0:
                        try: D = list(struct.unpack(f'<{nD}h', f.read(nD * 2)))
                        except struct.error: D = []
                        
            nodes.append({'A': A, 'B': B, 'C': C, 'D': D})
        return nodes

    def load(self):
        with open(self.nac_path, 'rb') as f:
            if f.read(3) != b'NAC': raise ValueError("Not a valid NAC file")
            f.read(2) 
            n_in, n_out, _ = struct.unpack('<HHB', f.read(5))
            raw = struct.unpack('<H11Q', f.read(90))
            ops_off, cmap_off, cnst_off, perm_off, trng_off = raw[2], raw[3], raw[4], raw[5], raw[9]

            if cmap_off > 0:
                f.seek(cmap_off); f.read(4)
                for _ in range(struct.unpack('<I', f.read(4))[0]):
                    oid, nl = struct.unpack('<HB', f.read(3))
                    self.id_to_canonical[oid] = f.read(nl).decode('utf-8')

            if cnst_off > 0:
                f.seek(cnst_off); f.read(4)
                for _ in range(struct.unpack('<I', f.read(4))[0]):
                    const_id, type_code, length = struct.unpack('<HBH', f.read(5))
                    if type_code == 1: val = struct.unpack('<?', f.read(length))[0]
                    elif type_code == 2: val = struct.unpack('<q', f.read(length))[0]
                    elif type_code == 3: val = struct.unpack('<d', f.read(length))[0]
                    elif type_code == 4: val = f.read(length).decode('utf-8')
                    elif type_code == 5: val = list(struct.unpack(f'<{length}i', f.read(length * 4))) if length > 0 else []
                    elif type_code == 6: val = list(struct.unpack(f'<{length}f', f.read(length * 4))) if length > 0 else []
                    else: val = None
                    self.constants[const_id] = val

            if perm_off > 0:
                f.seek(perm_off); f.read(4)
                for _ in range(struct.unpack('<I', f.read(4))[0]):
                    pid, pl = struct.unpack('<HB', f.read(3))
                    self.permutations[pid] = tuple(f.read(pl).decode('utf-8'))

            if ops_off > 0:
                f.seek(ops_off)
                tag = f.read(4)
                if tag == b'OPS ':
                    self.parsed_nodes_ops = self._read_ops_section(f, n_out)
                
            if trng_off > 0:
                f.seek(trng_off)
                tag = f.read(4)
                if tag == b'TRNG':
                    self.parsed_nodes_trng = self._read_ops_section(f, n_out)

        # Обработка кросс-ссылок (OPS <-> TRNG)
        train_counter = 1
        ops_to_train_idx = {}
        
        for i, node in enumerate(self.parsed_nodes_trng):
            name = self.id_to_canonical.get(node['A'], "")
            # Ищем saved_activation_from_OPS
            if name == "<INPUT>" and node['B'] == 4 and len(node['C']) > 1:
                ops_idx = node['C'][1]
                if ops_idx not in ops_to_train_idx:
                    ops_to_train_idx[ops_idx] = train_counter
                    train_counter += 1
                t_id = ops_to_train_idx[ops_idx]
                tag = f"train{t_id}"
                if tag not in self.ops_tags[ops_idx]:
                    self.ops_tags[ops_idx].append(tag)
                    
        # Распространяем теги [trainX] на потребителей активаций в графе TRNG
        for i, node in enumerate(self.parsed_nodes_trng):
            for d in node.get('D', []):
                if d != 0:
                    parent_idx = i + d
                    if 0 <= parent_idx < len(self.parsed_nodes_trng):
                        parent_node = self.parsed_nodes_trng[parent_idx]
                        p_name = self.id_to_canonical.get(parent_node['A'], "")
                        if p_name == "<INPUT>" and parent_node['B'] == 4 and len(parent_node['C']) > 1:
                            ops_idx = parent_node['C'][1]
                            if ops_idx in ops_to_train_idx:
                                t_id = ops_to_train_idx[ops_idx]
                                tag = f"train{t_id}"
                                if tag not in self.trng_tags[i]:
                                    self.trng_tags[i].append(tag)

    def set_active_graph(self, target='OPS'):
        if target == 'OPS':
            self.parsed_nodes = self.parsed_nodes_ops
            self.active_tags = self.ops_tags
        else:
            self.parsed_nodes = self.parsed_nodes_trng
            self.active_tags = self.trng_tags
        self._build_graph()

    def _clean_name(self, name: str) -> str:
        name = name.replace("aten.", "").replace("nac.", "")
        if name.endswith(".default"): name = name[:-8]
        if name == "_native_batch_norm_legit_no_training": name = "batch_norm"
        if name == "scaled_dot_product_attention": name = "attention"
        return name

    def _build_graph(self):
        self.op_names = {}
        self.adj_out = {}
        self.adj_in = {}
        
        for i, node in enumerate(self.parsed_nodes):
            name = self.id_to_canonical.get(node['A'], "")
            if name.startswith("<") or (name == "<INPUT>" and node['B'] in (1, 3, 4)): continue
            self.op_names[i] = self._clean_name(name)
            self.adj_out[i] = []
            self.adj_in[i] = []

        for i, node in enumerate(self.parsed_nodes):
            if i not in self.op_names: continue
            for d in node['D']:
                if d != 0:
                    parent_idx = i + d
                    if parent_idx in self.op_names:
                        self.adj_out[parent_idx].append(i)
                        self.adj_in[i].append(parent_idx)

    def find_linear_ngrams(self, min_n=3, max_n=5) -> Counter:
        ngrams = Counter()
        def dfs_linear(current_node, current_path):
            if len(current_path) >= min_n:
                seq = " -> ".join([self.op_names[idx] for idx in current_path])
                ngrams[seq] += 1
            if len(current_path) >= max_n: return
            for child in self.adj_out[current_node]:
                dfs_linear(child, current_path + [child])
        for start_node in self.op_names: dfs_linear(start_node, [start_node])
        return ngrams

    def _draw_ascii_diamond(self, start_node: int, end_node: int, paths: List[List[int]], op_names: Dict[int, str]) -> str:
        all_ids = set([start_node, end_node])
        for p in paths: all_ids.update(p)
        sorted_ids = sorted(list(all_ids))

        counts = Counter(op_names[nid] for nid in sorted_ids)
        indexed_names = {}
        seen = Counter()
        junctions = {start_node, end_node}
        
        for nid in sorted_ids:
            name = op_names[nid]
            if nid in junctions:
                indexed_names[nid] = f"{name}[{seen[name]}]"
                seen[name] += 1
            else:
                indexed_names[nid] = name

        start_str = indexed_names[start_node]
        end_str = indexed_names[end_node]

        clean_paths = []
        for p in paths:
            inner = p[1:-1]
            if not inner: clean_paths.append("") 
            else: clean_paths.append(" -> ".join(indexed_names[nid] for nid in inner))

        clean_paths.sort(key=len)
        max_len = max((len(p) for p in clean_paths if p), default=5)
        max_len = max(max_len, 5)

        lines = []
        for i, p in enumerate(clean_paths):
            p_padded = ("-" * max_len) if p == "" else p + (" " + "-" * (max_len - len(p) - 1) if max_len - len(p) - 1 > 0 else "")
            if i == 0: lines.append(f"{start_str} -+-> {p_padded} -+-> {end_str}")
            elif i == len(clean_paths) - 1: lines.append(f"{' ' * len(start_str)} \\-> {p_padded} -/")
            else: lines.append(f"{' ' * len(start_str)} |-> {p_padded} -|")
        return "\n".join(lines)

    def find_closed_chains(self, op_names, adj_out, max_depth=6) -> Counter:
        motifs = Counter()
        for start_node in op_names:
            paths_to = {} 
            def dfs_paths(current_node, current_path):
                if len(current_path) > 1:
                    end_node = current_path[-1]
                    if end_node not in paths_to: paths_to[end_node] = []
                    paths_to[end_node].append(current_path)
                if len(current_path) < max_depth:
                    for child in adj_out.get(current_node, []):
                        if child not in current_path: dfs_paths(child, current_path + [child])
            dfs_paths(start_node, [start_node])

            for end_node, paths in paths_to.items():
                if len(paths) >= 2:
                    if len(set([p[1] for p in paths])) == 1: continue 
                    if len(set([p[-2] for p in paths])) == 1: continue 
                    ascii_art = self._draw_ascii_diamond(start_node, end_node, paths, op_names)
                    motifs[ascii_art] += 1
        return motifs

    def get_compressed_graph(self):
        c_names = dict(self.op_names)
        c_out = {k: list(v) for k, v in self.adj_out.items()}
        c_in = {k: list(v) for k, v in self.adj_in.items()}

        changed = True
        while changed:
            changed = False
            for u in list(c_names.keys()):
                if u not in c_names: continue
                if len(c_out[u]) == 1:
                    v = c_out[u][0]
                    if len(c_in[v]) == 1 and u != v:
                        c_names[u] = f"[{c_names[u]}->{c_names[v]}]"
                        c_out[u] = c_out[v]
                        for w in c_out[v]:
                            c_in[w].remove(v)
                            c_in[w].append(u)
                        del c_names[v]
                        del c_out[v]
                        del c_in[v]
                        changed = True
                        break 
        return c_names, c_out

    # ─── 4/5. СТРОГИЙ ПОИСК МАКРО-БЛОКОВ С ПАРНЫМИ СВЯЗЯМИ И КОНСТАНТАМИ ───
    def _enumerate_graph_paths(self, max_length: int, cap: int = 2_000_000) -> Dict[int, Dict[Tuple[str, ...], List[List[int]]]]:
        paths_by_len: Dict[int, Dict[Tuple[str, ...], List[List[int]]]] = defaultdict(lambda: defaultdict(list))
        total = 0

        def dfs(path: List[int]):
            nonlocal total
            sig = tuple(self.op_names[x] for x in path)
            paths_by_len[len(path)][sig].append(list(path))
            total += 1
            if total >= cap or len(path) >= max_length: return
            last = path[-1]
            for child in self.adj_out.get(last, []):
                if child not in path:
                    path.append(child)
                    dfs(path)
                    path.pop()
                    if total >= cap: return

        for start_node in self.op_names:
            if total >= cap: break
            dfs([start_node])

        return paths_by_len

    @staticmethod
    def _select_disjoint_instances(insts: List[List[int]]) -> List[List[int]]:
        sorted_insts = sorted(insts, key=lambda p: tuple(p))
        used: Set[int] = set()
        selected = []
        for p in sorted_insts:
            if used.isdisjoint(p):
                selected.append(p)
                used.update(p)
        return selected

    def _grow_isomorphic_subgraph(self, seed_insts: List[List[int]]) -> Tuple[set, List[Dict[int, int]]]:
        seed_insts = sorted(seed_insts, key=lambda inst: min(inst))
        K = len(seed_insts)
        V0 = set(seed_insts[0])
        maps = [{seed_insts[0][i]: seed_insts[k][i] for i in range(len(seed_insts[0]))} for k in range(K)]
        
        claimed_by = {}
        for k in range(K):
            for node in seed_insts[k]:
                claimed_by[node] = k
                
        queue = list(seed_insts[0])
        while queue:
            u0 = queue.pop(0)
            
            for v0 in self.adj_out.get(u0, []):
                if v0 in V0 or v0 not in self.op_names: continue
                valid = True
                matched = [v0]
                for k in range(1, K):
                    uk = maps[k][u0]
                    cands = [c for c in self.adj_out.get(uk, []) 
                             if c in self.op_names and self.op_names[c] == self.op_names[v0] 
                             and c not in maps[k].values()]
                    if len(cands) == 1: matched.append(cands[0])
                    elif len(cands) > 1:
                        try:
                            idx = self.adj_out[u0].index(v0)
                            if self.adj_out[uk][idx] in cands: matched.append(self.adj_out[uk][idx])
                            else: valid = False; break
                        except: valid = False; break
                    else: valid = False; break
                        
                if valid and len(set(matched)) == K:
                    collision = False
                    for k, vk in enumerate(matched):
                        if vk in claimed_by and claimed_by[vk] != k:
                            collision = True; break
                    if collision: continue 
                    
                    V0.add(v0)
                    for k in range(K): 
                        maps[k][v0] = matched[k]
                        claimed_by[matched[k]] = k
                    queue.append(v0)
                    
            for v0 in self.adj_in.get(u0, []):
                if v0 in V0 or v0 not in self.op_names: continue
                valid = True
                matched = [v0]
                for k in range(1, K):
                    uk = maps[k][u0]
                    cands = [p for p in self.adj_in.get(uk, []) 
                             if p in self.op_names and self.op_names[p] == self.op_names[v0] 
                             and p not in maps[k].values()]
                    if len(cands) == 1: matched.append(cands[0])
                    elif len(cands) > 1:
                        try:
                            idx = self.adj_in[u0].index(v0)
                            if self.adj_in[uk][idx] in cands: matched.append(self.adj_in[uk][idx])
                            else: valid = False; break
                        except: valid = False; break
                    else: valid = False; break
                        
                if valid and len(set(matched)) == K:
                    collision = False
                    for k, vk in enumerate(matched):
                        if vk in claimed_by and claimed_by[vk] != k:
                            collision = True; break
                    if collision: continue
                    
                    V0.add(v0)
                    for k in range(K): 
                        maps[k][v0] = matched[k]
                        claimed_by[matched[k]] = k
                    queue.append(v0)
        return V0, maps

    def _get_inter_pattern_tags(self, V0: set, maps: List[Dict[int, int]]) -> Tuple[Dict[int, List[str]], Dict[int, List[str]]]:
        K = len(maps)
        out_tags = defaultdict(list)
        in_tags = defaultdict(list)
        if K < 2: return in_tags, out_tags

        per_transition_edges = []
        for k in range(K - 1):
            map_k = maps[k]
            map_next = maps[k+1]
            inv_map_next = {v: k_ for k_, v in map_next.items()}
            vk_vals = set(map_k.values())

            edges_k = set()
            for u0 in V0:
                uk = map_k.get(u0)
                if uk is None: continue
                for child_k in self.adj_out.get(uk, []):
                    if child_k in inv_map_next and child_k not in vk_vals:
                        v0 = inv_map_next[child_k]
                        edges_k.add((u0, v0))
            per_transition_edges.append(edges_k)

        inter_edges = set.intersection(*per_transition_edges)
        sorted_inter = sorted(list(inter_edges))
        for idx, (u0, v0) in enumerate(sorted_inter, 1):
            out_tags[u0].append(f"out{idx}")
            in_tags[v0].append(f"in{idx}")
        return in_tags, out_tags

    def _internal_edges(self, V0: set) -> List[Tuple[int, int]]:
        E = []
        for u in V0:
            for v in self.adj_out.get(u, []):
                if v in V0: E.append((u, v))
        return E

    def _chain_signature(self, V0: set) -> Optional[Tuple[Tuple[str, ...], List[int]]]:
        E = self._internal_edges(V0)
        out_deg = Counter(); in_deg = Counter()
        adj = defaultdict(list)
        for u, v in E:
            out_deg[u] += 1; in_deg[v] += 1; adj[u].append(v)
        if any(out_deg[u] > 1 or in_deg[u] > 1 for u in V0): return None
        sources = [u for u in V0 if in_deg[u] == 0]
        if len(sources) != 1: return None
        order = [sources[0]]
        while len(order) < len(V0):
            nxt = adj.get(order[-1])
            if not nxt: return None
            order.append(nxt[0])
        if len(set(order)) != len(V0): return None
        sig = tuple(self.op_names[x] for x in order)
        return sig, order

    def _format_node_consts(self, u0: int, maps: List[Dict[int, int]]) -> str:
        all_inst_consts = []
        for k in range(len(maps)):
            uk = maps[k].get(u0)
            if uk is None:
                all_inst_consts.append(tuple())
                continue
            
            node_data = self.parsed_nodes[uk]
            c_ids = node_data.get('C', [])
            A = node_data['A']
            
            vals = []
            if A >= 10 and c_ids:
                for cid in c_ids: vals.append(self.constants.get(cid))
            elif A < 10 and self.id_to_canonical.get(A) == "<INPUT>" and node_data['B'] == 3:
                if len(c_ids) > 1: vals.append(self.constants.get(c_ids[1]))
                    
            def make_hashable(v):
                if isinstance(v, list): return tuple(v)
                return v
            all_inst_consts.append(tuple(make_hashable(v) for v in vals))

        if not all_inst_consts or all(not c for c in all_inst_consts): return ""
        first_c = all_inst_consts[0]
        is_identical = all(c == first_c for c in all_inst_consts)

        def format_val(val_tuple):
            strs = []
            for v in val_tuple:
                if isinstance(v, tuple): strs.append(f"[{','.join(str(x) for x in v)}]")
                elif isinstance(v, float): strs.append(f"{v:.6g}")
                else: strs.append(str(v))
            return ",".join(strs)

        if is_identical:
            if not first_c: return ""
            return f"({format_val(first_c)})"
        else:
            formatted_insts = []
            for c in all_inst_consts:
                if c: formatted_insts.append(f"[{format_val(c)}]")
                else: formatted_insts.append("[]")
            return f"({','.join(formatted_insts)})"

    def _format_node_external_tags(self, u0: int, maps: List[Dict[int, int]]) -> str:
        all_inst_tags = []
        for k in range(len(maps)):
            uk = maps[k].get(u0)
            if uk is None:
                all_inst_tags.append(tuple())
                continue
            tags = tuple(self.active_tags.get(uk, []))
            all_inst_tags.append(tags)

        if not all_inst_tags or all(not t for t in all_inst_tags): return ""

        first_t = all_inst_tags[0]
        is_identical = all(t == first_t for t in all_inst_tags)

        if is_identical:
            if not first_t: return ""
            return f"[{','.join(first_t)}]"
        else:
            formatted = []
            for t in all_inst_tags:
                if t: formatted.append(f"[{','.join(t)}]")
                else: formatted.append("[]")
            return f"({','.join(formatted)})"

    def _extract_subgraph_topology(self, V0: set, maps: List[Dict[int, int]]) -> str:
        E_internal = self._internal_edges(V0)
        in_tags, out_tags = self._get_inter_pattern_tags(V0, maps)
        
        adj_out_local = defaultdict(list)
        adj_in_local = defaultdict(list)
        out_deg = Counter()
        in_deg = Counter()
        
        for u, v in E_internal:
            adj_out_local[u].append(v)
            adj_in_local[v].append(u)
            out_deg[u] += 1
            in_deg[v] += 1

        junctions = {u for u in V0 if out_deg[u] > 1 or in_deg[u] > 1}
        
        local_names = {}
        seen = Counter()
        for u in sorted(list(V0)):
            name = self.op_names[u]
            const_str = self._format_node_consts(u, maps)
            ext_tags_str = self._format_node_external_tags(u, maps)
            
            if u in junctions:
                base_label = f"{name}{const_str}{ext_tags_str}[{seen[name]}]"
                seen[name] += 1
            else:
                base_label = f"{name}{const_str}{ext_tags_str}"
                
            tags = in_tags.get(u, []) + out_tags.get(u, [])
            if tags: local_names[u] = f"{base_label}[{','.join(tags)}]"
            else: local_names[u] = base_label

        endpoints = junctions.copy()
        for u in V0:
            if out_deg[u] == 0 or in_deg[u] == 0 or u in in_tags or u in out_tags: endpoints.add(u)
        if not endpoints and V0: endpoints.add(min(V0))

        paths = []
        visited_path_edges = set()
        for u in sorted(list(endpoints)):
            for v in sorted(adj_out_local[u]):
                if (u, v) in visited_path_edges: continue
                path = [u, v]
                visited_path_edges.add((u, v))
                curr = v
                while curr not in endpoints and out_deg[curr] == 1:
                    nxt = sorted(adj_out_local[curr])[0]
                    path.append(nxt)
                    visited_path_edges.add((curr, nxt))
                    curr = nxt
                paths.append(path)

        sig_map = defaultdict(list)
        for p in paths:
            mid_names = tuple(self.op_names[x] for x in p[1:-1])
            sig = (p[0], p[-1], mid_names)
            sig_map[sig].append(p)

        path_strs = []
        remaining_edges = set(E_internal)
        
        for sig, p_list in sig_map.items():
            if len(p_list) > 1:
                rep = p_list[0]
                names = [local_names[rep[0]]] + [self.op_names[x] + self._format_node_consts(x, maps) + self._format_node_external_tags(x, maps) for x in rep[1:-1]] + [local_names[rep[-1]]]
                path_strs.append(f"{len(p_list)} * ({' -> '.join(names)})")
                for p in p_list:
                    for i in range(len(p)-1): remaining_edges.discard((p[i], p[i+1]))

        while remaining_edges:
            adj = defaultdict(list)
            in_d = Counter()
            nodes_in_rem = set()
            for u, v in remaining_edges:
                adj[u].append(v)
                in_d[v] += 1
                if u not in in_d: in_d[u] = 0
                nodes_in_rem.add(u); nodes_in_rem.add(v)
                
            def get_longest_path(start_node):
                if start_node in memo: return memo[start_node]
                best_p = [start_node]
                for nxt in sorted(adj[start_node]):
                    p = [start_node] + get_longest_path(nxt)
                    if len(p) > len(best_p): best_p = p
                memo[start_node] = best_p
                return best_p

            memo = {}
            best_path = []
            for start_node in sorted(list(nodes_in_rem)):
                if in_d[start_node] == 0:
                    p = get_longest_path(start_node)
                    if len(p) > len(best_path): best_path = p
                        
            if not best_path:
                for start_node in sorted(list(nodes_in_rem)):
                    p = get_longest_path(start_node)
                    if len(p) > len(best_path): best_path = p
            if not best_path: break

            names = []
            for x in best_path:
                if x in endpoints: names.append(local_names[x])
                else: names.append(self.op_names[x] + self._format_node_consts(x, maps) + self._format_node_external_tags(x, maps))
                    
            path_strs.append(" -> ".join(names))
            for i in range(len(best_path)-1): remaining_edges.discard((best_path[i], best_path[i+1]))

        def sort_key(s): return ('*' in s, len(s))
        path_strs.sort(key=sort_key, reverse=True)
        return ",\n  ".join(path_strs)

    def find_complex_blocks(self, min_length=3) -> Counter:
        valid_indices = sorted(self.op_names.keys())
        if not valid_indices: return Counter()

        n = len(valid_indices)
        max_l = min(n // 2, 25)
        if max_l < min_length: return Counter()

        paths_by_len = self._enumerate_graph_paths(max_l)

        candidates = []
        for l in range(min_length, max_l + 1):
            for sig, insts in paths_by_len.get(l, {}).items():
                disjoint_insts = self._select_disjoint_instances(insts)
                if len(disjoint_insts) >= 2:
                    candidates.append({'length': l, 'insts': disjoint_insts})

        unique_topologies = {} 
        for cand in candidates:
            V0, maps = self._grow_isomorphic_subgraph(cand['insts'])
            if not V0: continue
            
            frozen_V0 = frozenset(V0)
            extra_nodes = max(0, len(V0) - cand['length'])
            score = (len(V0) + extra_nodes * 2) * (len(maps) ** 3)
            
            if frozen_V0 not in unique_topologies or score > unique_topologies[frozen_V0]['score']:
                unique_topologies[frozen_V0] = {
                    'V0': V0, 'maps': maps, 'score': score
                }
                
        accepted_blocks = list(unique_topologies.values())
        accepted_blocks.sort(key=lambda x: (x['score'], len(x['maps'])), reverse=True)
        
        filtered_blocks = []
        for B in accepted_blocks:
            is_subpattern = False
            for A in filtered_blocks:
                if len(A['V0']) > len(B['V0']) and len(A['maps']) >= len(B['maps']):
                    overlap_count = 0
                    for map_b in B['maps']:
                        b_nodes = set(map_b.values())
                        for map_a in A['maps']:
                            if b_nodes.issubset(set(map_a.values())):
                                overlap_count += 1
                                break
                    if overlap_count == len(B['maps']):
                        is_subpattern = True
                        break
            if not is_subpattern:
                filtered_blocks.append(B)
        
        motifs = Counter()
        covered_nodes = set()
        
        for cand in filtered_blocks:
            V0 = cand['V0']
            
            if len(V0 & covered_nodes) > 0.5 * len(V0): continue
            covered_nodes.update(V0)
            
            topology_str = self._extract_subgraph_topology(V0, cand['maps'])

            count = len(cand['maps'])
            chain = self._chain_signature(V0)
            if chain is not None:
                sig, _ = chain
                exact_insts = paths_by_len.get(len(V0), {}).get(sig, [])
                if len(exact_insts) > count:
                    count = len(exact_insts)

            motifs[topology_str] = count
            
        return motifs

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python NAC_miner.py <model.nac>")
        sys.exit(1)

    miner = NacMiner(sys.argv[1])
    miner.load()

    miner.set_active_graph('OPS')
    
    print("\n" + "="*70)
    print(" LEVEL 1: RAW LINEAR N-GRAMS")
    print("="*70)
    for seq, count in sorted(miner.find_linear_ngrams().items(), key=lambda x: x[1], reverse=True)[:5]: 
        if count > 1: print(f"[{count:>2} times] : {seq}")

    print("\n" + "="*70)
    print(" LEVEL 2: STRICT CLOSED CHAINS (WITH AUTOMATIC NODE INDEXING)")
    print("="*70)
    branches = miner.find_closed_chains(miner.op_names, miner.adj_out, max_depth=6)
    for motif, count in branches.most_common(5):
        print(f"\n[{count} TIMES] Topology:")
        print(motif)

    print("\n" + "="*70)
    print(" LEVEL 3: COMPRESSED MACRO-BLOCKS")
    print("="*70)
    c_names, c_out = miner.get_compressed_graph()
    macro_branches = miner.find_closed_chains(c_names, c_out, max_depth=4)
    for motif, count in macro_branches.most_common(5):
        print(f"\n[{count} TIMES] Macro-Architecture:")
        print(motif)

    print("\n" + "="*70)
    print(" LEVEL 4: COMPLEX REPEATING SUBGRAPHS (EXACT TOPOLOGY MAX-SUBGRAPHS)")
    print("="*70)
    complex_blocks = miner.find_complex_blocks(min_length=3)
    for motif, count in complex_blocks.most_common(10):
        print(f"\n[{count} TIMES] Maximal Repeating Subgraph:")
        print(f"  {motif}")

    if miner.parsed_nodes_trng:
        miner.set_active_graph('TRNG')
        print("\n" + "="*70)
        print(" LEVEL 5: TRAINING GRAPH REPEATING SUBGRAPHS")
        print("="*70)
        trng_complex_blocks = miner.find_complex_blocks(min_length=3)
        for motif, count in trng_complex_blocks.most_common(10):
            print(f"\n[{count} TIMES] Maximal Repeating Training Subgraph:")
            print(f"  {motif}")
