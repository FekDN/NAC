# Copyright (c) 2026 Dmitry Feklin (FeklinDN@gmail.com) GNU General Public License v3.0
#
# NAC Compiler: Converts a .nac binary graph into a standalone Python/NumPy script
# with symbolic formula folding, dynamic macro-block extraction, and HIERARCHICAL FOR-LOOP auto-generation.

import sys
import os
import struct
import copy
import json
import argparse
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Set, Optional
import numpy as np

try:
    from NAC_kernels import NAC_OPS
except ImportError:
    NAC_OPS = {}

class NacCompiler:
    CODE_TO_CATEGORY = {
        'Q': 'offset', 'K': 'offset', 'V': 'offset', 'M': 'offset', 'B': 'offset',
        'W': 'offset', 'T': 'offset', 'P': 'offset', 'S': 'const', 'A': 'const',
        'f': 'const', 'i': 'const', 'b': 'const', 's': 'const', 'c': 'const',
    }

    OP_TRANSLATION = {
        "nac.add": "({0} + {1})",
        "nac.sub": "({0} - {1})",
        "nac.mul": "({0} * {1})",
        "nac.div": "({0} / {1})",
        "aten.add.Tensor": "({0} + {1})",
        "aten.sub.Tensor": "({0} - {1})",
        "aten.mul.Tensor": "({0} * {1})",
        "aten.div.Tensor": "({0} / {1})",
        "aten.pow.Tensor_Scalar": "({0} ** {1})",
        "nac.pow": "({0} ** {1})",
        "nac.view": "{0}.reshape({1})",
        "aten.view.default": "{0}.reshape({1})",
        "nac.transpose": "np.swapaxes({0}, {1}, {2})",
        "aten.transpose.int": "np.swapaxes({0}, {1}, {2})",
        "nac.matmul": "({0} @ {1})",
        "aten.matmul.default": "({0} @ {1})",
        "aten.tanh.default": "np.tanh({0})",
        "aten.relu.default": "np.maximum({0}, 0)",
        "nac.where": "np.where({0}, {1}, {2})",
        "aten.where.self": "np.where({0}, {1}, {2})",
        "aten.unsqueeze.default": "np.expand_dims({0}, {1})",
        "aten.squeeze.default": "np.squeeze({0}, {1})",
        "aten.cat.default": "np.concatenate({0}, axis={1})",
        "aten.clone.default": "{0}.copy()",
        "nac.clone": "{0}.copy()"
    }

    def __init__(self, nac_path: str):
        self.nac_path = nac_path
        self.id_to_canonical = {2: "<INPUT>", 3: "<OUTPUT>", 6: "<CONTROL_FLOW>", 7: "<CONVERGENCE>"}
        self.id_to_canonical.update(NAC_OPS)
        self.permutations = {}
        self.parsed_nodes = []
        self.constants = {}
        self.param_id_to_name = {}
        self.input_names = []
        self.op_names = {}
        self.adj_out = defaultdict(list)
        self.adj_in = defaultdict(list)
        
        # Resources for extraction
        self.parameters = {}
        self.tensor_offsets = {}
        self.resources = {}
        self.proc_manifest = None
        self.orch_bytecode = None
        self.orch_constants = {}
        self.arrays = {}

    def _dequantize(self, arr: np.ndarray, metadata: Dict) -> np.ndarray:
        q_type = metadata.get('quant_type')
        if q_type == 'INT8_TENSOR': return arr.astype(np.float32) * metadata.get('scale', 1.0)
        if q_type == 'INT8_CHANNEL':
            scales = np.array(metadata['scales'], dtype=np.float32)
            shape = [1] * arr.ndim
            shape[metadata.get('axis', 0)] = -1
            return arr.astype(np.float32) * scales.reshape(shape)
        if q_type == 'BLOCK_FP8':
            block_size = metadata['block_size']
            original_shape = metadata['original_shape']
            scales = np.array(metadata['scales'], dtype=np.float32)
            arr_fp32 = arr.astype(np.float32)
            num_blocks = arr_fp32.shape[0] // block_size
            blocked_tensor = arr_fp32.reshape(num_blocks, block_size)
            dequantized_blocks = blocked_tensor * scales.reshape(-1, 1)
            flat_tensor = dequantized_blocks.flatten()
            num_original_elements = np.prod(original_shape) if original_shape else 0
            truncated_tensor = flat_tensor[:num_original_elements]
            return truncated_tensor.reshape(original_shape)
        if arr.dtype == np.float16: return arr.astype(np.float32)
        return arr

    # ─────────────────────────────────────────────────────────────────── load ──

    def load(self):
        with open(self.nac_path, 'rb') as f:
            if f.read(3) != b'NAC': raise ValueError("Not a valid NAC file")
            version, raw_quant_id = struct.unpack('<BB', f.read(2))
            n_in, n_out, _ = struct.unpack('<HHB', f.read(5))
            
            self.weights_stored_internally = (raw_quant_id & 0x80) != 0

            header_bytes = f.read(90)
            self.d_model, mmap_off, ops_off, cmap_off, cnst_off, perm_off, data_off, proc_off, orch_off, trng_off, rsrc_off, arrs_off = struct.unpack('<H11Q', header_bytes)

            if cmap_off > 0:
                f.seek(cmap_off); f.read(4)
                for _ in range(struct.unpack('<I', f.read(4))[0]):
                    oid, nl = struct.unpack('<HB', f.read(3))
                    self.id_to_canonical[oid] = f.read(nl).decode('utf-8')

            if cnst_off > 0:
                f.seek(cnst_off); f.read(4)
                for _ in range(struct.unpack('<I', f.read(4))[0]):
                    cid, tc, length = struct.unpack('<HBH', f.read(5))
                    if tc == 1: val = struct.unpack('<?', f.read(length))[0]
                    elif tc == 2: val = struct.unpack('<q', f.read(length))[0]
                    elif tc == 3: val = struct.unpack('<d', f.read(length))[0]
                    elif tc == 4: val = f.read(length).decode('utf-8')
                    elif tc == 5: val = list(struct.unpack(f'<{length}i', f.read(length * 4))) if length > 0 else []
                    elif tc == 6: val = list(struct.unpack(f'<{length}f', f.read(length * 4))) if length > 0 else []
                    else: val = None
                    self.constants[cid] = val

            if perm_off > 0:
                f.seek(perm_off); f.read(4)
                for _ in range(struct.unpack('<I', f.read(4))[0]):
                    pid, pl = struct.unpack('<HB', f.read(3))
                    self.permutations[pid] = tuple(f.read(pl).decode('utf-8'))

            if ops_off > 0:
                f.seek(ops_off); f.read(4)
                n_ops = struct.unpack('<I', f.read(4))[0]
                for _ in range(n_ops):
                    A, B = struct.unpack('<BB', f.read(2))
                    C, D = [], []
                    op_name = self.id_to_canonical.get(A)
                    if A < 10:
                        if op_name == "<INPUT>":
                            nC, nD = (2 if B in (1, 2, 3, 4, 5) else 0), 0
                        elif op_name == "<OUTPUT>":
                            if B == 3: nC, nD = 2, 2
                            elif B == 4: nC, nD = 0, 1
                            else: nC, nD = n_out + 1, n_out
                        elif op_name == "<CONVERGENCE>":
                            nc, = struct.unpack('<h', f.read(2))
                            C = ([nc] + list(struct.unpack(f'<{nc}h', f.read(nc * 2)))) if nc > 0 else [nc]
                            D = list(struct.unpack('<h', f.read(2)))
                            self.parsed_nodes.append({'A': A, 'B': B, 'C': C, 'D': D})
                            continue
                        else:
                            nC, nD = 0, 0
                        if nC > 0: C = list(struct.unpack(f'<{nC}h', f.read(nC * 2)))
                        if nD > 0: D = list(struct.unpack(f'<{nD}h', f.read(nD * 2)))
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
                    self.parsed_nodes.append({'A': A, 'B': B, 'C': C, 'D': D})

            # --- Extraction Load Logic ---
            if data_off > 0:
                f.seek(data_off); f.read(4)
                for _ in range(struct.unpack('<I', f.read(4))[0]):
                    pid, nl = struct.unpack('<HH', f.read(4))
                    self.param_id_to_name[pid] = f.read(nl).decode('utf-8')
                for _ in range(struct.unpack('<I', f.read(4))[0]):
                    iidx, nl = struct.unpack('<HH', f.read(4))
                    self.input_names.append(f.read(nl).decode('utf-8'))
                    
                if self.weights_stored_internally:
                    num_tensors = struct.unpack('<I', f.read(4))[0]
                    numpy_dtype_map = {0:np.float32, 1:np.float64, 2:np.float16, 3:"<bf16>", 4:np.int32, 5:np.int64, 6:np.int16, 7:np.int8, 8:np.uint8, 9:np.bool_}
                    quant_code_to_str = {0:'none', 1:'FP16', 2:'INT8_TENSOR', 3:'INT8_CHANNEL', 4:'BLOCK_FP8'}
                    for _ in range(num_tensors):
                        p_id, meta_len, data_len = struct.unpack('<HIQ', f.read(14))
                        meta_bytes = f.read(meta_len)
                        data_offset = f.tell()
                        data_bytes = f.read(data_len)
                        
                        meta_offset, meta = 0, {}
                        dtype_id, rank = struct.unpack_from('<BB', meta_bytes, meta_offset); meta_offset += 2
                        shape = list(struct.unpack_from(f'<{rank}I', meta_bytes, meta_offset)) if rank > 0 else []; meta_offset += rank * 4
                        quant_type_str = quant_code_to_str.get(struct.unpack_from('<B', meta_bytes, meta_offset)[0], 'none'); meta_offset += 1
                        meta['quant_type'] = quant_type_str
                        
                        if quant_type_str == 'INT8_TENSOR':
                            meta['scale'], = struct.unpack_from('<f', meta_bytes, meta_offset)
                        elif quant_type_str == 'INT8_CHANNEL':
                            meta['axis'], num_scales = struct.unpack_from('<BI', meta_bytes, meta_offset); meta_offset += 5
                            meta['scales'] = list(struct.unpack_from(f'<{num_scales}f', meta_bytes, meta_offset))
                        elif quant_type_str == 'BLOCK_FP8':
                            meta['block_size'], original_rank = struct.unpack_from('<HB', meta_bytes, meta_offset); meta_offset += 3
                            meta['original_shape'] = list(struct.unpack_from(f'<{original_rank}I', meta_bytes, meta_offset)) if original_rank > 0 else []; meta_offset += original_rank * 4
                            num_scales, = struct.unpack_from('<I', meta_bytes, meta_offset); meta_offset += 4
                            meta['scales'] = list(struct.unpack_from(f'<{num_scales}f', meta_bytes, meta_offset))

                        self.tensor_offsets[p_id] = {'offset': data_offset, 'length': data_len, 'meta': meta}
                        dtype = numpy_dtype_map.get(dtype_id, np.float32)
                        arr = (np.frombuffer(data_bytes, dtype=np.uint16).reshape(shape).astype(np.uint32) << 16).view(np.float32).copy() if dtype == "<bf16>" else np.frombuffer(data_bytes, dtype=dtype).reshape(shape).copy()
                        self.parameters[p_id] = self._dequantize(arr, meta)

            if proc_off > 0:
                f.seek(proc_off); f.read(4)
                self.proc_manifest = f.read(struct.unpack('<I', f.read(4))[0])

            if rsrc_off > 0:
                f.seek(rsrc_off); f.read(4)
                for _ in range(struct.unpack('<I', f.read(4))[0]):
                    name_len = struct.unpack('<H', f.read(2))[0]
                    filename = f.read(name_len).decode('utf-8')
                    data_len = struct.unpack('<I', f.read(4))[0]
                    self.resources[filename] = f.read(data_len)

            if orch_off > 0:
                f.seek(orch_off)
                if f.read(4) == b'ORCH':
                    bytecode_len, constants_count = struct.unpack('<II', f.read(8))
                    if bytecode_len > 0:
                        self.orch_bytecode = f.read(bytecode_len)
                        for _ in range(constants_count):
                            const_id, type_code, length = struct.unpack('<HBH', f.read(5))
                            if type_code == 1: val = struct.unpack('<?', f.read(length))[0]
                            elif type_code == 2: val = struct.unpack('<q', f.read(length))[0]
                            elif type_code == 3: val = struct.unpack('<d', f.read(length))[0]
                            elif type_code == 4: val = f.read(length).decode('utf-8')
                            elif type_code == 5: val = list(struct.unpack(f'<{length}i', f.read(length * 4))) if length > 0 else []
                            elif type_code == 6: val = list(struct.unpack(f'<{length}f', f.read(length * 4))) if length > 0 else []
                            else: val = None
                            self.orch_constants[const_id] = val

            if arrs_off > 0:
                f.seek(arrs_off)
                if f.read(4) == b'ARRS':
                    num_arrays = struct.unpack('<I', f.read(4))[0]
                    numpy_dtype_map = {
                        0: np.float32, 1: np.float64, 2: np.float16, 
                        4: np.int32, 5: np.int64, 6: np.int16, 
                        7: np.int8, 8: np.uint8, 9: np.bool_
                    }
                    for _ in range(num_arrays):
                        name_len = struct.unpack('<H', f.read(2))[0]
                        arr_name = f.read(name_len).decode('utf-8')
                        dtype_id, rank = struct.unpack('<BB', f.read(2))
                        shape = list(struct.unpack(f'<{rank}I', f.read(rank * 4))) if rank > 0 else []
                        data_len = struct.unpack('<Q', f.read(8))[0]
                        data_bytes = f.read(data_len)
                        dtype = numpy_dtype_map.get(dtype_id, np.float32)
                        self.arrays[arr_name] = np.frombuffer(data_bytes, dtype=dtype).reshape(shape).copy()

    # ─────────────────────────────────────────────────── extract ──

    def extract(self, out_dir: str, py_module_name: str):
        print(f"Extracting resources to '{out_dir}'...")
        os.makedirs(out_dir, exist_ok=True)
        
        if self.parameters:
            try:
                from safetensors.numpy import save_file
                tensors = {self.param_id_to_name[pid].replace('.', '_'): arr for pid, arr in self.parameters.items() if pid in self.param_id_to_name}
                save_file(tensors, os.path.join(out_dir, "weights.safetensors"))
                print(f" -> Saved weights.safetensors ({len(tensors)} tensors)")
            except ImportError:
                print(" -> [WARNING] pip install safetensors is required to extract weights.")
        else:
            print(" -> [INFO] No internal weights found (likely external).")

        if self.arrays:
            try:
                from safetensors.numpy import save_file
                save_file(self.arrays, os.path.join(out_dir, "arrays.safetensors"))
                print(f" -> Saved arrays.safetensors ({len(self.arrays)} arrays)")
            except ImportError:
                pass

        if self.proc_manifest:
            with open(os.path.join(out_dir, "tokenizer_manifest.tisa"), "wb") as f:
                f.write(self.proc_manifest)
            print(" -> Saved tokenizer_manifest.tisa")
            
        for name, content in self.resources.items():
            with open(os.path.join(out_dir, name), "wb") as f:
                f.write(content)
            print(f" -> Saved resource: {name}")

        if self.orch_bytecode:
            with open(os.path.join(out_dir, "mep_bytecode.bin"), "wb") as f:
                f.write(self.orch_bytecode)
            with open(os.path.join(out_dir, "mep_constants.json"), "w", encoding="utf-8") as f:
                json.dump(self.orch_constants, f, indent=2, default=str)
            print(" -> Saved MEP bytecode & constants")

        model_class_name = os.path.basename(self.nac_path).split('.')[0].replace('-', '_').capitalize() + "Model"
        
        runner_code = f"""import os
import sys
import json
import argparse
import numpy as np

# Bind parent directory so it can import the compiled model
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from {py_module_name} import {model_class_name}
except ImportError:
    print(f"Error: Could not import {{'{py_module_name}'}}. Make sure it was compiled.")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Run extracted MEP and Python model")
    parser.add_argument('--mode', choices=['infer', 'train', 'infer_train'], default='infer', help="Execution mode (default: infer)")
    parser.add_argument('args', nargs='*', help="Input arguments for the model (e.g. prompt or image path)")
    ns = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    weights_path = os.path.join(base_dir, 'weights.safetensors')
    
    print("1. Loading Python compiled model...")
    model = {model_class_name}(safetensors_path=weights_path if os.path.exists(weights_path) else None)
    
    arrays = {{}}
    arrays_path = os.path.join(base_dir, 'arrays.safetensors')
    if os.path.exists(arrays_path):
        try:
            from safetensors.numpy import load_file
            arrays = load_file(arrays_path)
            print(f"2. Loaded {{len(arrays)}} arrays.")
        except Exception as e:
            print("Array load failed:", e)

    tokenizer = None
    if os.path.exists(os.path.join(base_dir, 'tokenizer_manifest.tisa')):
        try:
            from TISA_tokenizer import TISAVM
            vm_res = {{}}
            # Try load Unigram/BPE vocab
            for vfile in ['vocab.json', 'vocab.b']:
                vf = os.path.join(base_dir, vfile)
                if os.path.exists(vf):
                    if vfile.endswith('.json'):
                        with open(vf, 'r', encoding='utf-8') as f: vm_res['vocab'] = json.load(f)
                    else:
                        with open(vf, 'rb') as f:
                            import struct
                            content = f.read()
                            num_entries, = struct.unpack_from('<I', content, 0)
                            offset = 4 + num_entries * 4
                            vm_res['vocab'] = {{}}
                            for _ in range(num_entries):
                                key_len, = struct.unpack_from('<H', content, offset); offset += 2
                                key = content[offset:offset+key_len].decode('utf-8'); offset += key_len
                                val, _ = struct.unpack_from('<if', content, offset); offset += 8
                                vm_res['vocab'][key] = val
                    break
            
            tokenizer = TISAVM(vm_res)
            with open(os.path.join(base_dir, 'tokenizer_manifest.tisa'), 'rb') as f:
                tokenizer.manifest = f.read()
            print("3. TISA Tokenizer initialized successfully.")
        except Exception as e:
            print("Tokenizer setup failed or skipped:", e)

    if os.path.exists(os.path.join(base_dir, 'mep_bytecode.bin')):
        try:
            import sys
            import NAC_run
            import MEP_interpreter
            
            OriginalNacRuntime = NAC_run.NacRuntime
            
            # --- MEP Safe Mock ---
            # We inherit from the original NacRuntime to preserve static methods 
            # like load_dynamic_file and preprocess_image_for_imagenet.
            class FakeNacRuntime(OriginalNacRuntime):
                def __init__(self, *args, **kwargs): 
                    pass # Bypass .nac loading
                def run(self, inputs): 
                    return model.run(inputs)
                def run_training_step(self, *args, **kwargs):
                    if hasattr(model, 'run_training_step'): 
                        return model.run_training_step(*args, **kwargs)
                    return 0.0
                def save_weights(self, *args, **kwargs): 
                    pass

            # Absolutely bulletproof Monkey Patching at module level
            NAC_run.NacRuntime = FakeNacRuntime
            MEP_interpreter.NacRuntime = FakeNacRuntime
            sys.modules['NAC_run'].NacRuntime = FakeNacRuntime
            
            from MEP_interpreter import MEPInterpreter
            
            with open(os.path.join(base_dir, 'mep_bytecode.bin'), 'rb') as f:
                bytecode = f.read()
            with open(os.path.join(base_dir, 'mep_constants.json'), 'r', encoding='utf-8') as f:
                consts = {{int(k): v for k, v in json.load(f).items()}}
            
            print(f"\\n[Info] Mode: {{ns.mode}}, CLI arguments: {{ns.args}}")
            if not ns.args:
                print("[Info] No CLI arguments provided. If the model requires inputs, it will wait for manual typing (look for '>').")
            
            # Use our custom interpreter class
            interp = MEPInterpreter(bytecode, consts, pre_answers=ns.args, arrays=arrays, exec_mode=ns.mode)
            
            # Pre-inject resources just in case
            interp.resources[0] = FakeNacRuntime()
            if tokenizer:
                interp.resources[1] = tokenizer
                
            print("\\n--- Running full MEP Pipeline ---", flush=True)
            res = interp.run()
            print(f"\\nPipeline Result: {{res}}")
        except Exception as e:
            import traceback
            print("MEP Execution failed:")
            traceback.print_exc()
    else:
        print("\\nNo MEP Orchestrator found. You can instantiate the model and run `.forward(...)` manually.")

if __name__ == '__main__':
    main()
"""
        with open(os.path.join(out_dir, "test_execution.py"), "w", encoding="utf-8") as f:
            f.write(runner_code)
        print(f"\nExtraction complete! Go to '{out_dir}' and run 'python test_execution.py' to test the integration.")

    # ─────────────────────────────────────────────────── graph helpers ──

    def _tensor_sources(self, args: List[Dict]) -> List[int]:
        out = []
        for arg in args:
            if arg.get('is_list'):
                for e in arg['val']:
                    if e.get('is_tensor'):
                        out.append(e['val'])
            elif arg.get('is_tensor'):
                out.append(arg['val'])
        return out

    def _depends_on_any(self, start_id: int, target_set: Set[int]) -> bool:
        visited: Set[int] = set()
        queue = [start_id]
        while queue:
            u = queue.pop()
            if u in visited: continue
            visited.add(u)
            if u in target_set: return True
            for pred in self.adj_in.get(u, []):
                if pred not in visited:
                    queue.append(pred)
        return False

    def _topo_sort_subset(self, nodes: List[int]) -> List[int]:
        node_set = set(nodes)
        in_deg: Dict[int, int] = {u: 0 for u in nodes}
        succ: Dict[int, List[int]] = {u: [] for u in nodes}

        for u in nodes:
            args = self.get_node_args(u)
            seen_preds: Set[int] = set()
            for src in self._tensor_sources(args):
                if src in node_set and src not in seen_preds:
                    seen_preds.add(src)
                    in_deg[u] += 1
                    succ[src].append(u)

        queue = [u for u in nodes if in_deg[u] == 0]
        queue.sort()
        result: List[int] = []
        while queue:
            u = queue.pop(0)
            result.append(u)
            for v in succ[u]:
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    queue.append(v)
                    queue.sort()

        for u in nodes:
            if u not in result:
                result.append(u)
        return result

    def _get_full_topo_sort(self) -> Tuple[List[int], Dict[int, List[int]]]:
        nodes = list(self.op_names.keys())
        in_deg = {u: 0 for u in nodes}
        succ = {u: [] for u in nodes}
        
        for u in nodes:
            args = self.get_node_args(u)
            for src in self._tensor_sources(args):
                if src in in_deg:
                    in_deg[u] += 1
                    succ[src].append(u)
                    
        queue = [u for u in nodes if in_deg[u] == 0]
        queue.sort()
        res = []
        while queue:
            u = queue.pop(0)
            res.append(u)
            for v in succ[u]:
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    queue.append(v)
                    queue.sort()
                    
        for u in nodes:
            if u not in res:
                res.append(u)
        return res, succ

    def _is_topologically_valid(self, V_k: Set[int], topo_idx: Dict[int, int], true_succ: Dict[int, List[int]]) -> bool:
        boundary = set()
        for u in V_k:
            for child in true_succ.get(u, []):
                if child not in V_k:
                    boundary.add(child)
                    
        if not boundary: return True
        max_idx = max(topo_idx[u] for u in V_k)
        
        queue = list(boundary)
        visited = set(boundary)
        
        while queue:
            curr = queue.pop(0)
            for child in true_succ.get(curr, []):
                if child in V_k:
                    return False
                if child not in visited:
                    if topo_idx.get(child, float('inf')) < max_idx:
                        visited.add(child)
                        queue.append(child)
        return True

    # ─────────────────────────────── pattern discovery ──

    def _enumerate_graph_paths(self, max_length: int, cap: int = 1_000_000) -> Dict[int, Dict[Tuple[str, ...], List[List[int]]]]:
        paths_by_len = defaultdict(lambda: defaultdict(list))
        total = 0
        def dfs(path: List[int]):
            nonlocal total
            sig = tuple(self.op_names[x] for x in path)
            paths_by_len[len(path)][sig].append(list(path))
            total += 1
            if total >= cap or len(path) >= max_length: return
            last = path[-1]
            for child in self.adj_out.get(last, []):
                if child not in self.op_names: continue
                if self.op_names[child] == "<OUTPUT>": continue
                if child not in path:
                    path.append(child)
                    dfs(path)
                    path.pop()
                    if total >= cap: return

        for start_node in list(self.op_names.keys()):
            if start_node not in self.op_names: continue
            if self.op_names[start_node] == "<OUTPUT>": continue
            if total >= cap: break
            dfs([start_node])
        return paths_by_len

    def _select_disjoint_instances(self, insts: List[List[int]]) -> List[List[int]]:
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
        claimed_by = {node: k for k in range(K) for node in seed_insts[k]}
        queue = list(seed_insts[0])

        while queue:
            u0 = queue.pop(0)

            for v0 in list(self.adj_out.get(u0, [])):
                if v0 in V0 or v0 not in self.op_names: continue
                matched = [v0]
                valid = True
                for k in range(1, K):
                    uk = maps[k][u0]
                    cands = [c for c in self.adj_out.get(uk, [])
                             if c in self.op_names
                             and self.op_names[c] == self.op_names[v0]
                             and c not in maps[k].values()]
                    if len(cands) == 1: matched.append(cands[0])
                    elif len(cands) > 1:
                        try: matched.append(self.adj_out[uk][self.adj_out[u0].index(v0)])
                        except: valid = False; break
                    else: valid = False; break
                if valid and len(set(matched)) == K:
                    if not any(matched[k] in claimed_by and claimed_by[matched[k]] != k for k in range(K)):
                        V0.add(v0)
                        for k in range(K): maps[k][v0] = matched[k]; claimed_by[matched[k]] = k
                        queue.append(v0)

            for v0 in list(self.adj_in.get(u0, [])):
                if v0 in V0 or v0 not in self.op_names: continue
                matched = [v0]
                valid = True
                for k in range(1, K):
                    uk = maps[k][u0]
                    cands = [p for p in self.adj_in.get(uk, [])
                             if p in self.op_names
                             and self.op_names[p] == self.op_names[v0]
                             and p not in maps[k].values()]
                    if len(cands) == 1: matched.append(cands[0])
                    elif len(cands) > 1:
                        try: matched.append(self.adj_in[uk][self.adj_in[u0].index(v0)])
                        except: valid = False; break
                    else: valid = False; break
                if valid and len(set(matched)) == K:
                    if not any(matched[k] in claimed_by and claimed_by[matched[k]] != k for k in range(K)):
                        V0.add(v0)
                        for k in range(K): maps[k][v0] = matched[k]; claimed_by[matched[k]] = k
                        queue.append(v0)

        return V0, maps

    def find_complex_blocks(self, min_length=2) -> List[Dict]:
        valid_indices = sorted(k for k, v in self.op_names.items() if v != "<OUTPUT>")
        if not valid_indices: return []

        max_l = min(len(valid_indices) // 2, 15)
        if max_l < min_length: max_l = min_length
        
        topo_order, true_succ = self._get_full_topo_sort()
        topo_idx = {u: i for i, u in enumerate(topo_order)}

        paths_by_len = self._enumerate_graph_paths(max_l)
        candidates = []
        for l in range(min_length, max_l + 1):
            for sig, insts in paths_by_len.get(l, {}).items():
                disjoint_insts = self._select_disjoint_instances(insts)
                if len(disjoint_insts) >= 2:
                    candidates.append({'insts': disjoint_insts})

        unique_topologies = {}
        for cand in candidates:
            V0, maps = self._grow_isomorphic_subgraph(cand['insts'])
            if not V0: continue
            frozen_V0 = frozenset(V0)
            extra = max(0, len(V0) - len(cand['insts'][0]))
            score = (len(V0) + extra * 2) * (len(maps) ** 3)
            if frozen_V0 not in unique_topologies or score > unique_topologies[frozen_V0]['score']:
                unique_topologies[frozen_V0] = {'V0': V0, 'maps': maps, 'score': score}

        accepted_blocks = list(unique_topologies.values())
        accepted_blocks.sort(key=lambda x: (x['score'], len(x['maps'])), reverse=True)

        final_blocks = []

        for cand in accepted_blocks:
            valid_maps = []
            if not cand['maps']: continue
            ref_map = cand['maps'][0]

            for map_k in cand['maps']:
                isomorphic = True
                for u0 in cand['V0']:
                    args0 = self.get_node_args(ref_map[u0])
                    argsk = self.get_node_args(map_k[u0])
                    if len(args0) != len(argsk): isomorphic = False; break

                    for j in range(len(args0)):
                        if args0[j].get('is_list') != argsk[j].get('is_list'):
                            isomorphic = False; break
                        if args0[j].get('is_list'):
                            if len(args0[j]['val']) != len(argsk[j]['val']): isomorphic = False; break
                            for e0, ek in zip(args0[j]['val'], argsk[j]['val']):
                                if e0['is_tensor'] != ek['is_tensor']: isomorphic = False; break
                                if e0['is_tensor']:
                                    in_ref = e0['val'] in ref_map.values()
                                    in_k = ek['val'] in map_k.values()
                                    if in_ref != in_k: isomorphic = False; break
                                    if in_ref:
                                        src_u0 = next((ou for ou, mv in ref_map.items() if mv == e0['val']), None)
                                        if src_u0 is not None and map_k.get(src_u0) != ek['val']:
                                            isomorphic = False; break
                        else:
                            if args0[j]['is_tensor'] != argsk[j]['is_tensor']: isomorphic = False; break
                            if args0[j]['is_tensor']:
                                in_ref = args0[j]['val'] in ref_map.values()
                                in_k = argsk[j]['val'] in map_k.values()
                                if in_ref != in_k: isomorphic = False; break
                                if in_ref:
                                    src_u0 = next((ou for ou, mv in ref_map.items() if mv == args0[j]['val']), None)
                                    if src_u0 is not None and map_k.get(src_u0) != argsk[j]['val']:
                                        isomorphic = False; break
                    if not isomorphic: break

                if isomorphic:
                    V_k = set(map_k.values())
                    if self._is_topologically_valid(V_k, topo_idx, true_succ):
                        valid_maps.append(map_k)

            if len(valid_maps) >= 2:
                cand['maps'] = valid_maps
                final_blocks.append(cand)

        return final_blocks

    # ─────────────────────────────────────────────── arg helpers ──

    def get_node_args(self, i: int) -> List[Dict]:
        if hasattr(self, 'synthetic_nodes') and i in self.synthetic_nodes:
            return self.synthetic_nodes[i]['args']
        node = self.parsed_nodes[i]
        op_name = self.id_to_canonical.get(node['A'], "")
        args = []
        B, C, D = node['B'], node['C'], node['D']
        perm = self.permutations.get(B)

        if op_name == "<OUTPUT>":
            for d in D:
                args.append({'is_tensor': True, 'val': i + d})
        elif op_name in ("getitem", "operator.getitem", "aten.select.int"):
            if len(D) > 0: args.append({'is_tensor': True, 'val': i + D[0]})
            args.append({'is_tensor': False, 'val': self.constants.get(C[0]) if C else 0})
        elif perm:
            c_idx = 0
            for d_val, p_code in zip(D, perm):
                if d_val != 0:
                    args.append({'is_tensor': True, 'val': i + d_val})
                else:
                    cv = self.constants.get(C[c_idx]) if c_idx < len(C) else None
                    args.append({'is_tensor': False, 'val': cv})
                    c_idx += 1
        else:
            for d_val in D:
                if d_val != 0:
                    args.append({'is_tensor': True, 'val': i + d_val})
        return args

    def _update_node_arg(self, child_id: int, old_val: int, new_val: int, out_idx: Optional[int] = -1):
        """
        out_idx semantics:
          -1   : Do not touch (keep existing out_idx, used for mapping loops)
          None : Clear out_idx entirely (used when a macro collapses to a single return)
          >= 0 : Set out_idx to this value (used when a macro has multiple returns)
        """
        if child_id not in self.synthetic_nodes:
            op_name = self.op_names.get(child_id,
                self.id_to_canonical.get(self.parsed_nodes[child_id]['A'] if child_id < len(self.parsed_nodes) else 0, ""))
            self.synthetic_nodes[child_id] = {
                'op': op_name,
                'args': copy.deepcopy(self.get_node_args(child_id)),
                'outputs_count': 1
            }
        for arg in self.synthetic_nodes[child_id]['args']:
            if arg.get('is_list'):
                for elem in arg['val']:
                    if elem.get('is_tensor') and elem['val'] == old_val:
                        elem['val'] = new_val
                        if out_idx is None:
                            elem.pop('out_idx', None)
                        elif out_idx != -1:
                            elem['out_idx'] = out_idx
            else:
                if arg.get('is_tensor') and arg['val'] == old_val:
                    arg['val'] = new_val
                    if out_idx is None:
                        arg.pop('out_idx', None)
                    elif out_idx != -1:
                        arg['out_idx'] = out_idx

    # ─────────────────────────── list-arg difference check ──

    @staticmethod
    def _list_args_differ(list0: List[Dict], listk: List[Dict],
                          map0_vals: Set[int], mapk_vals: Set[int]) -> bool:
        if len(list0) != len(listk): return True
        for e0, ek in zip(list0, listk):
            is_list0 = e0.get('is_list', False)
            is_listk = ek.get('is_list', False)
            if is_list0 != is_listk: return True
            if is_list0:
                if NacCompiler._list_args_differ(e0['val'], ek['val'], map0_vals, mapk_vals):
                    return True
            else:
                t0 = e0.get('is_tensor', False)
                tk = ek.get('is_tensor', False)
                if t0 != tk: return True
                if t0:
                    in0 = e0['val'] in map0_vals
                    ink = ek['val'] in mapk_vals
                    if in0 != ink: return True
                    if not in0 and e0['val'] != ek['val']: return True
                else:
                    if e0.get('val') != ek.get('val'): return True
        return False

    def _is_external_input(self, u0: int, j: int, args_all: List[List[Dict]], maps: List[Dict]) -> bool:
        arg0 = args_all[0][j]
        map0_vals = set(maps[0].values())

        if arg0.get('is_list'):
            list0 = arg0['val']
            for k in range(1, len(maps)):
                argk = args_all[k][j] if j < len(args_all[k]) else {}
                if not argk.get('is_list'): return True
                if self._list_args_differ(list0, argk['val'], map0_vals, set(maps[k].values())):
                    return True
            for e in list0:
                if e.get('is_tensor') and e['val'] not in map0_vals:
                    return True
            return False

        if arg0.get('is_tensor'):
            val0 = arg0['val']
            if val0 not in map0_vals: return True
            for k in range(1, len(maps)):
                argk = args_all[k][j] if j < len(args_all[k]) else {}
                if not argk.get('is_tensor'): return True
                valk = argk['val']
                if valk not in set(maps[k].values()): return True
                src_u0 = next((ou for ou, mv in maps[0].items() if mv == val0), None)
                if src_u0 is None or maps[k].get(src_u0) != valk: return True
            return False

        val0 = arg0.get('val')
        for k in range(1, len(maps)):
            argk = args_all[k][j] if j < len(args_all[k]) else {}
            if argk.get('val') != val0: return True
        return False

    # ─────────────────────────── macro extraction ──

    def _macro_output_nodes(self, V0: set, maps: List[Dict]) -> List[int]:
        macro_outs = []
        sorted_V0 = self._topo_sort_subset(list(V0))
        for u0 in sorted_V0:
            is_out = False
            for map_k in maps:
                uk = map_k[u0]
                for child in self.adj_out.get(uk, []):
                    if child not in map_k.values():
                        is_out = True; break
                if is_out: break
            if is_out:
                macro_outs.append(u0)
        if not macro_outs:
            macro_outs.append(sorted_V0[-1])
        return macro_outs

    def _extract_macro(self, block: Dict, b_idx: int) -> List[int]:
        V0 = block['V0']
        maps = block['maps']
        ref_map = maps[0]

        sorted_V0 = self._topo_sort_subset(list(V0))
        macro_inputs_list = []
        for u0 in sorted_V0:
            args_all = [self.get_node_args(map_k[u0]) for map_k in maps]
            if not args_all[0]: continue
            for j in range(len(args_all[0])):
                if self._is_external_input(u0, j, args_all, maps):
                    macro_inputs_list.append((u0, j))

        macro_output_u0s = self._macro_output_nodes(V0, maps)
        input_mapping = {(u0, j): f"in_{idx}" for idx, (u0, j) in enumerate(macro_inputs_list)}

        body_ops = []
        for u0 in sorted_V0:
            actual_node = ref_map[u0]
            if actual_node in self.synthetic_nodes:
                op  = self.synthetic_nodes[actual_node]['op']
                args = self.synthetic_nodes[actual_node]['args']
            else:
                op  = self.op_names.get(actual_node,
                      self.id_to_canonical.get(self.parsed_nodes[actual_node]['A']
                                               if actual_node < len(self.parsed_nodes) else 0, ""))
                args = self.get_node_args(actual_node)
            body_ops.append({
                'u0': u0, 'internal_id': actual_node,
                'op': op, 'args': copy.deepcopy(args)
            })

        self.macro_defs[b_idx] = {
            'inputs': macro_inputs_list,
            'input_mapping': input_mapping,
            'outputs_count': len(macro_output_u0s),
            'body_ops': body_ops,
            'macro_outputs': [ref_map[u0] for u0 in macro_output_u0s]
        }

        new_nodes = []
        for map_k in maps:
            new_id = self.next_node_id
            self.next_node_id += 1
            new_nodes.append(new_id)

            inst_args = []
            for (u0, j) in macro_inputs_list:
                node_args = self.get_node_args(map_k[u0])
                inst_args.append(node_args[j] if j < len(node_args) else {'is_tensor': False, 'val': None})

            self.synthetic_nodes[new_id] = {
                'op': f"macro_pattern_{b_idx}",
                'args': inst_args,
                'macro_b_idx': b_idx,
                'outputs_count': len(macro_output_u0s)
            }
            self.op_names[new_id] = f"macro_pattern_{b_idx}"
            self.adj_in[new_id] = []
            self.adj_out[new_id] = []

            for arg in inst_args:
                if arg.get('is_list'):
                    for e in arg['val']:
                        if e.get('is_tensor'):
                            src = e['val']
                            self.adj_in[new_id].append(src)
                            if src in self.adj_out:
                                self.adj_out[src] = [
                                    new_id if v in map_k.values() else v
                                    for v in self.adj_out[src]
                                ]
                elif arg.get('is_tensor'):
                    src = arg['val']
                    self.adj_in[new_id].append(src)
                    if src in self.adj_out:
                        self.adj_out[src] = [
                            new_id if v in map_k.values() else v
                            for v in self.adj_out[src]
                        ]

            for out_idx, u0 in enumerate(macro_output_u0s):
                actual_out_node = map_k[u0]
                for child in list(self.adj_out.get(actual_out_node, [])):
                    if child not in map_k.values():
                        self.adj_out[new_id].append(child)
                        if child in self.adj_in:
                            self.adj_in[child] = [
                                new_id if v == actual_out_node else v
                                for v in self.adj_in[child]
                            ]
                        # Fix: explicitly set or clear out_idx
                        real_out_idx = out_idx if len(macro_output_u0s) > 1 else None
                        self._update_node_arg(child, actual_out_node, new_id, real_out_idx)

            for u in map_k.values():
                self.op_names.pop(u, None)
                self.adj_in.pop(u, None)
                self.adj_out.pop(u, None)

            for src in self.adj_in[new_id]:
                if src in self.adj_out:
                    self.adj_out[src] = list(dict.fromkeys(self.adj_out[src]))
            self.adj_in[new_id] = list(dict.fromkeys(self.adj_in[new_id]))

        return new_nodes

    # ─────────────────────────────────────────── chain / loop ──

    def _find_chains(self, nodes: List[int]) -> List[List[int]]:
        chains = []
        used: Set[int] = set()
        for start in nodes:
            if start in used: continue
            chain = [start]
            used.add(start)
            curr = start
            while True:
                next_node = None
                for candidate in nodes:
                    if candidate in used: continue
                    for arg in self.get_node_args(candidate):
                        if arg.get('is_list'):
                            if any(e.get('is_tensor') and e['val'] == curr for e in arg['val']):
                                next_node = candidate; break
                        elif arg.get('is_tensor') and arg['val'] == curr:
                            next_node = candidate; break
                    if next_node: break
                if next_node:
                    chain.append(next_node)
                    used.add(next_node)
                    curr = next_node
                else:
                    break
            if len(chain) >= 2:
                chains.append(chain)
        return chains

    def _collapse_loop(self, loop_nodes: List[int]):
        first_node = loop_nodes[0]
        b_idx = self.synthetic_nodes[first_node]['macro_b_idx']
        num_iters = len(loop_nodes)
        macro_def = self.macro_defs[b_idx]
        num_args = len(macro_def['inputs'])

        input_roles: Dict[int, str] = {}
        chain_map: Dict[int, int] = {}

        for j in range(num_args):
            is_chain = True
            for k in range(1, num_iters):
                arg_k_list = self.get_node_args(loop_nodes[k])
                arg_k = arg_k_list[j] if j < len(arg_k_list) else {}
                if arg_k.get('is_tensor') and arg_k['val'] == loop_nodes[k - 1]:
                    out_idx = arg_k.get('out_idx', 0)
                    if j not in chain_map:
                        chain_map[j] = out_idx
                    elif chain_map[j] != out_idx:
                        is_chain = False
                else:
                    is_chain = False
            input_roles[j] = 'chained' if is_chain else 'iterable'

        loop_set = set(loop_nodes)
        
        for j, role in input_roles.items():
            if role != 'iterable': continue
            for k in range(1, num_iters):
                arg_k_list = self.get_node_args(loop_nodes[k])
                arg_k = arg_k_list[j] if j < len(arg_k_list) else {}
                sources = []
                if arg_k.get('is_list'):
                    sources = [e['val'] for e in arg_k['val'] if e.get('is_tensor')]
                elif arg_k.get('is_tensor'):
                    sources = [arg_k['val']]
                for src in sources:
                    if self._depends_on_any(src, loop_set):
                        return
                        
        for k in range(num_iters - 1):
            u = loop_nodes[k]
            for child in self.adj_out.get(u, []):
                if child not in loop_set:
                    return
                    
        loop_sig = (b_idx, num_iters, frozenset(chain_map.items()))
        if loop_sig in self.loop_signatures:
            l_idx = self.loop_signatures[loop_sig]
        else:
            l_idx = self.next_l_idx
            self.next_l_idx += 1
            self.loop_signatures[loop_sig] = l_idx
            self.loop_defs[l_idx] = {
                'b_idx': b_idx, 'num_iters': num_iters,
                'input_roles': input_roles, 'chain_map': chain_map
            }

        new_id = self.next_node_id
        self.next_node_id += 1

        loop_args = []
        for j in range(num_args):
            if input_roles[j] == 'chained':
                loop_args.append(self.get_node_args(loop_nodes[0])[j])
            else:
                elems = []
                for k in range(num_iters):
                    arg_list = self.get_node_args(loop_nodes[k])
                    elems.append(arg_list[j] if j < len(arg_list) else {'is_tensor': False, 'val': None})
                loop_args.append({'is_tensor': False, 'is_list': True, 'val': elems})

        self.synthetic_nodes[new_id] = {
            'op': f"loop_pattern_{l_idx}",
            'args': loop_args,
            'outputs_count': macro_def['outputs_count']
        }
        self.op_names[new_id] = f"loop_pattern_{l_idx}"
        self.adj_in[new_id] = []
        self.adj_out[new_id] = []

        for j in range(num_args):
            if input_roles[j] == 'chained':
                arg = loop_args[j]
                if arg.get('is_tensor'):
                    src = arg['val']
                    self.adj_in[new_id].append(src)
                    if src in self.adj_out:
                        self.adj_out[src] = [new_id if v in loop_nodes else v for v in self.adj_out[src]]
            else:
                for elem in loop_args[j]['val']:
                    if elem.get('is_tensor'):
                        src = elem['val']
                        self.adj_in[new_id].append(src)
                        if src in self.adj_out:
                            self.adj_out[src] = [new_id if v in loop_nodes else v for v in self.adj_out[src]]

        for src in self.adj_in[new_id]:
            if src in self.adj_out:
                self.adj_out[src] = list(dict.fromkeys(self.adj_out[src]))
        self.adj_in[new_id] = list(dict.fromkeys(self.adj_in[new_id]))

        # Wire loop outputs (Fix: pass -1 so that indices are preserved as is)
        for u in loop_nodes:
            for child in list(self.adj_out.get(u, [])):
                if child not in loop_nodes:
                    if child not in self.adj_out[new_id]:
                        self.adj_out[new_id].append(child)
                    if child in self.adj_in:
                        self.adj_in[child] = [new_id if v == u else v for v in self.adj_in[child]]
                    self._update_node_arg(child, u, new_id, -1)

        for u in loop_nodes:
            self.op_names.pop(u, None)
            self.adj_in.pop(u, None)
            self.adj_out.pop(u, None)

    # ─────────────────────────── code rendering helpers ──

    def _format_const(self, val):
        if isinstance(val, str): return f"'{val}'"
        return str(val)

    def _render_arg_elem(self, e: Dict, internal_vars: Dict, is_macro_call: bool = False) -> str:
        if e.get('is_list'):
            return "[" + ", ".join(self._render_arg_elem(sub, internal_vars, is_macro_call) for sub in e['val']) + "]"
        if e.get('is_tensor'):
            node_id = e['val']
            var = internal_vars.get(node_id, getattr(self, 'global_vars', {}).get(node_id, f"unresolved_{node_id}"))
            
            if hasattr(self, 'weight_nodes') and node_id in self.weight_nodes:
                if not is_macro_call:
                    var = f"self.weights[{var}]"
            else:
                if e.get('out_idx') is not None and node_id in internal_vars: 
                    var += f"[{e['out_idx']}]"
            return var
        return self._format_const(e['val'])

    def _render_arg(self, arg: Dict, internal_vars: Dict, is_macro_call: bool = False) -> str:
        if arg.get('is_list'):
            return "[" + ", ".join(self._render_arg_elem(e, internal_vars, is_macro_call) for e in arg['val']) + "]"
        if arg.get('is_tensor'):
            node_id = arg['val']
            var = internal_vars.get(node_id, getattr(self, 'global_vars', {}).get(node_id, f"unresolved_{node_id}"))
            
            if hasattr(self, 'weight_nodes') and node_id in self.weight_nodes:
                if not is_macro_call:
                    var = f"self.weights[{var}]"
            else:
                if arg.get('out_idx') is not None and node_id in internal_vars: 
                    var += f"[{arg['out_idx']}]"
            return var
        return self._format_const(arg['val'])

    def _format_expr(self, op: str, call_args: List[str]) -> str:
        if op.startswith("macro_pattern_") or op.startswith("loop_pattern_"):
            return f"self.{op}({', '.join(call_args)})"
        if op in ("getitem", "operator.getitem", "aten.select.int"):
            return f"{call_args[0]}[{call_args[1]}]"
        if op in self.OP_TRANSLATION:
            try: return self.OP_TRANSLATION[op].format(*call_args)
            except IndexError: pass
            
        method_name = op.replace(".", "_")
        if not method_name.startswith("op_"):
            method_name = f"op_{method_name}"
            
        return f"self.ops.{method_name}({', '.join(call_args)})"

    # ─────────────────────── weight-name compression ──

    def _build_weight_name_constants(self, all_names: List[str]) -> Tuple[List[str], Dict[str, str]]:
        from collections import defaultdict

        unique_names = list(set(n for n in all_names if n))
        if not unique_names:
            return [], {}

        valid_substrings = defaultdict(int)
        for s in unique_names:
            boundaries = set([0, len(s)])
            for i, c in enumerate(s):
                if c == '_':
                    boundaries.add(i)
                    boundaries.add(i + 1)
                elif i > 0 and s[i-1].isalpha() and s[i].isdigit():
                    boundaries.add(i)
                elif i > 0 and s[i-1].isdigit() and s[i].isalpha():
                    boundaries.add(i)

            all_b = sorted(list(boundaries))
            
            for i in range(len(all_b)):
                for j in range(i+1, len(all_b)):
                    sub = s[all_b[i]:all_b[j]]
                    if any(c.isdigit() for c in sub):
                        continue
                    if len(sub) >= 4: 
                        valid_substrings[sub] += 1

        scored = []
        for sub, count in valid_substrings.items():
            if count >= 3:
                score = (len(sub) - 3) * count
                if score > 15:
                    scored.append((score, sub))
                    
        scored.sort(key=lambda x: x[0], reverse=True)
        
        selected_patterns = {}
        var_idx = 0
        active_strings = list(unique_names)
        
        for score, sub in scored:
            actual_count = sum(1 for s in active_strings if sub in s)
            if actual_count >= 3 and (len(sub) - 3) * actual_count > 15:
                var_name = f"P{var_idx}"
                selected_patterns[sub] = var_name
                var_idx += 1
                for i in range(len(active_strings)):
                    active_strings[i] = active_strings[i].replace(sub, f"{{{var_name}}}")

        const_defs = [f"{var} = '{sub}'" for sub, var in selected_patterns.items()]

        name_to_expr = {}
        for orig in unique_names:
            res = orig
            for sub, var in selected_patterns.items():
                res = res.replace(sub, f"{{{var}}}")
            if res != orig:
                name_to_expr[orig] = f'f"{res}"'
            else:
                name_to_expr[orig] = f'"{orig}"'

        return const_defs, name_to_expr

    def _format_arg_to_lines(self, arg: Dict, internal_vars: Dict, var_prefix: str, indent: str, is_macro_call: bool = False) -> Tuple[List[str], str]:
        if not arg.get('is_list'):
            return [], self._render_arg(arg, internal_vars, is_macro_call)
            
        list_items = [self._render_arg_elem(e, internal_vars, is_macro_call) for e in arg['val']]
        if not list_items:
            return [], "[]"
            
        inline_str = "[" + ", ".join(list_items) + "]"
        if len(inline_str) <= 120 and not any('\n' in item for item in list_items):
            return [], inline_str
            
        list_var_name = var_prefix
        if len(list_items) >= 3 and all(x == list_items[0] for x in list_items):
            return [f"{indent}{list_var_name} = [{list_items[0]}] * {len(list_items)}"], list_var_name

        if len(list_items) >= 3:
            prefix = list_items[0]
            for s in list_items[1:]:
                while prefix and not s.startswith(prefix): prefix = prefix[:-1]
            suffix = list_items[0]
            for s in list_items[1:]:
                while suffix and not s.endswith(suffix): suffix = suffix[1:]
                    
            if len(prefix) >= 2 and len(suffix) >= 1 and (len(prefix) + len(suffix)) < len(list_items[0]):
                middles = [s[len(prefix):len(s)-len(suffix)] for s in list_items]
                if all(m.isdigit() for m in middles):
                    int_middles = [int(m) for m in middles]
                    
                    wrapper_start = "" if is_macro_call else "self.weights["
                    wrapper_end   = "" if is_macro_call else "]"
                    
                    inner_p, inner_s = prefix, suffix
                    if inner_p.startswith("self.weights["):
                        inner_p = inner_p[13:]
                        wrapper_start = ""
                    if inner_s.endswith("]"):
                        inner_s = inner_s[:-1]
                        wrapper_end = ""
                        
                    is_fstr_single = inner_p.startswith("f'") and inner_s.endswith("'")
                    is_fstr_double = inner_p.startswith('f"') and inner_s.endswith('"')
                    is_str_single = inner_p.startswith("'") and inner_s.endswith("'")
                    is_str_double = inner_p.startswith('"') and inner_s.endswith('"')
                    
                    if is_fstr_single or is_fstr_double or is_str_single or is_str_double:
                        clean_p = inner_p[2:] if (is_fstr_single or is_fstr_double) else inner_p[1:]
                        clean_s = inner_s[:-1]
                        
                        if int_middles == list(range(int_middles[0], int_middles[-1] + 1)):
                            range_str = f"range({int_middles[0]}, {int_middles[-1] + 1})"
                            return [f"{indent}{list_var_name} = [{wrapper_start}f'{clean_p}{{k}}{clean_s}'{wrapper_end} for k in {range_str}]"], list_var_name
                        else:
                            arr_str = "[" + ", ".join(middles) + "]"
                            return [f"{indent}{list_var_name} = [{wrapper_start}f'{clean_p}{{k}}{clean_s}'{wrapper_end} for k in {arr_str}]"], list_var_name

        lines = [f"{indent}{list_var_name} = ["]
        for item in list_items: lines.append(f"{indent}    {item},")
        lines.append(f"{indent}]")
        return lines, list_var_name

    def _build_macro_code(self, b_idx: int) -> str:
        macro = self.macro_defs[b_idx]
        arg_names = [f"in_{j}" for j in range(len(macro['inputs']))]
        lines = [f"    def macro_pattern_{b_idx}(self, {', '.join(arg_names)}):"]

        body_internal_ids = [op['internal_id'] for op in macro['body_ops']]
        id_to_body = {op['internal_id']: op for op in macro['body_ops']}
        internal_id_set = set(body_internal_ids)

        in_deg: Dict[int, int] = {iid: 0 for iid in body_internal_ids}
        succ_map: Dict[int, List[int]] = {iid: [] for iid in body_internal_ids}
        for op_def in macro['body_ops']:
            iid = op_def['internal_id']
            for src in self._tensor_sources(op_def['args']):
                if src in internal_id_set:
                    in_deg[iid] += 1
                    succ_map[src].append(iid)

        queue_b = sorted([iid for iid in body_internal_ids if in_deg[iid] == 0])
        sorted_body_ids: List[int] = []
        while queue_b:
            iid = queue_b.pop(0)
            sorted_body_ids.append(iid)
            for v in succ_map[iid]:
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    queue_b.append(v)
                    queue_b.sort()
        for iid in body_internal_ids:
            if iid not in sorted_body_ids:
                sorted_body_ids.append(iid)

        internal_vars: Dict[int, str] = {}
        input_mapping = macro['input_mapping']

        for iid in sorted_body_ids:
            op_def = id_to_body[iid]
            u0   = op_def['u0']
            op   = op_def['op']
            args = op_def['args']

            call_args = []
            is_macro_call = op.startswith("macro_pattern_") or op.startswith("loop_pattern_")
            
            for arg_idx, arg in enumerate(args):
                if (u0, arg_idx) in input_mapping:
                    val_str = input_mapping[(u0, arg_idx)]
                    
                    # Динамически оборачиваем аргумент-параметр, если вызывается нативная функция
                    is_w = False
                    if arg.get('is_tensor') and arg['val'] in getattr(self, 'weight_nodes', set()):
                        is_w = True
                    elif arg.get('is_list') and any(e.get('is_tensor') and e['val'] in getattr(self, 'weight_nodes', set()) for e in arg['val']):
                        is_w = True
                        
                    if is_w and not is_macro_call:
                        if arg.get('is_list'):
                            val_str = f"[self.weights[w] for w in {val_str}]"
                        else:
                            val_str = f"self.weights[{val_str}]"
                            
                    call_args.append(val_str)
                else:
                    var_prefix = f"list_{iid}_{arg_idx}"
                    list_lines, arg_val = self._format_arg_to_lines(arg, internal_vars, var_prefix, "        ", is_macro_call)
                    lines.extend(list_lines)
                    call_args.append(arg_val)

            expr = self._format_expr(op, call_args)
            var_name = f"v_{iid}"
            internal_vars[iid] = var_name
            lines.append(f"        {var_name} = {expr}")

        ret_vars = [internal_vars.get(oid, f"unresolved_{oid}") for oid in macro['macro_outputs']]
        lines.append(f"        return {', '.join(ret_vars)}\n")
        return "\n".join(lines)

    def _build_loop_code(self, l_idx: int) -> str:
        loop   = self.loop_defs[l_idx]
        b_idx  = loop['b_idx']
        macro  = self.macro_defs[b_idx]
        arg_names = [f"in_{j}" for j in range(len(macro['inputs']))]

        lines = [f"    def loop_pattern_{l_idx}(self, {', '.join(arg_names)}):"]
        
        # Напрямую используем имена аргументов в качестве state-переменных
        state_vars = {}
        for j, role in loop['input_roles'].items():
            if role == 'chained':
                out_idx = loop['chain_map'][j]
                if out_idx not in state_vars:
                    state_vars[out_idx] = arg_names[j] # Например: state_vars[0] = 'in_0'

        # Fallback (на случай если выход не привязан к входу, хотя топологически это редкость)
        for out_idx in range(macro['outputs_count']):
            if out_idx not in state_vars:
                state_vars[out_idx] = f"state_{out_idx}"

        lines.append(f"        for i in range({loop['num_iters']}):")
        
        call_args = []
        for j, role in loop['input_roles'].items():
            if role == 'chained': call_args.append(state_vars[loop['chain_map'][j]])
            else: call_args.append(f"{arg_names[j]}[i]")

        ret_names = [state_vars[out_idx] for out_idx in range(macro['outputs_count'])]
        call_str  = f"self.macro_pattern_{b_idx}({', '.join(call_args)})"
        
        if len(ret_names) == 1: lines.append(f"            {ret_names[0]} = {call_str}")
        else: lines.append(f"            {', '.join(ret_names)} = {call_str}")

        lines.append(f"        return {', '.join(ret_names)}\n")
        return "\n".join(lines)

    def _build_forward_code(self) -> str:
        lines: List[str] = []
        user_input_vars: List[str] = []
        user_inputs_found = 0

        for i, node in enumerate(self.parsed_nodes):
            if self.id_to_canonical.get(node['A'], "") == "<INPUT>" and node['B'] == 0:
                var_name = self.input_names[user_inputs_found] if user_inputs_found < len(self.input_names) else f"input_{user_inputs_found}"
                user_input_vars.append(var_name)
                user_inputs_found += 1

        in_args_str = ", ".join(user_input_vars) if user_input_vars else "*args"
        lines.append(f"    def forward(self, {in_args_str}):")

        internal_vars: Dict[int, str] = {}
        user_inputs_found = 0
        for i, node in enumerate(self.parsed_nodes):
            op_name = self.id_to_canonical.get(node['A'], "")
            if op_name == "<INPUT>":
                B, C = node['B'], node['C']
                if B == 0:
                    vname = user_input_vars[user_inputs_found]
                    internal_vars[i] = vname
                    user_inputs_found += 1
                elif i in getattr(self, 'global_vars', {}):
                    internal_vars[i] = self.global_vars[i]
                else:
                    internal_vars[i] = f"unknown_input_{B}"
            elif op_name in ("<CONTROL_FLOW>", "<CONVERGENCE>", "<NONE>"):
                internal_vars[i] = "None"

        lines.append("        # --- Compute Graph ---")

        remaining_nodes = list(self.op_names.keys())

        arg_deps: Dict[int, Set[int]] = {}
        for u in remaining_nodes:
            args = self.synthetic_nodes[u]['args'] if u in self.synthetic_nodes else self.get_node_args(u)
            srcs: Set[int] = set()
            for src in self._tensor_sources(args):
                srcs.add(src)
            arg_deps[u] = srcs

        output_nodes  = [u for u in remaining_nodes if self.op_names.get(u) == "<OUTPUT>"]
        compute_nodes = [u for u in remaining_nodes if self.op_names.get(u) != "<OUTPUT>"]
        compute_set   = set(compute_nodes)

        in_degree: Dict[int, int] = {}
        true_adj_out: Dict[int, List[int]] = {u: [] for u in compute_nodes}
        for u in compute_nodes:
            cnt = 0
            for d in arg_deps[u]:
                if d in compute_set:
                    true_adj_out[d].append(u)
                    cnt += 1
            in_degree[u] = cnt

        queue = sorted([u for u in compute_nodes if in_degree[u] == 0])
        sorted_nodes: List[int] = []

        while len(sorted_nodes) < len(compute_nodes):
            if not queue:
                remaining = [u for u in compute_nodes if u not in sorted_nodes]
                remaining.sort(key=lambda x: (in_degree[x], x))
                queue.append(remaining[0])

            u = queue.pop(0)
            if u in sorted_nodes: continue
            sorted_nodes.append(u)
            for child in true_adj_out.get(u, []):
                if child in output_nodes: continue
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)
                    queue.sort()

        sorted_nodes.extend(output_nodes)

        for i in sorted_nodes:
            op = self.op_names[i]
            if op == "<INPUT>": continue
            if op == "<OUTPUT>":
                args = self.get_node_args(i)
                ret_vars = [self._render_arg(a, internal_vars, False) for a in args if a.get('is_tensor')]
                lines.append("")
                lines.append("        # --- Data Exit Points ---")
                lines.append(f"        return {', '.join(ret_vars)}")
                continue

            if op in ("<CONTROL_FLOW>", "<CONVERGENCE>", "<NONE>"):
                continue

            args = self.synthetic_nodes[i]['args'] if i in self.synthetic_nodes else self.get_node_args(i)
            call_args = []
            
            is_macro_call = op.startswith("macro_pattern_") or op.startswith("loop_pattern_")
            
            for arg_idx, arg in enumerate(args):
                var_prefix = f"list_{i}_{arg_idx}"
                list_lines, arg_val = self._format_arg_to_lines(arg, internal_vars, var_prefix, "        ", is_macro_call)
                lines.extend(list_lines)
                call_args.append(arg_val)

            expr = self._format_expr(op, call_args)
            var_name = f"v_{i}"
            internal_vars[i] = var_name
            lines.append(f"        {var_name} = {expr}")
            
        lines.append("")
        lines.append(f"    def run(self, inputs: list):")
        lines.append(f"        res = self.forward(*inputs)")
        lines.append(f"        return list(res) if isinstance(res, (tuple, list)) else [res]")

        return "\n".join(lines)

    # ─────────────────────────────────────────────────── compile ──

    def compile(self, output_file: str):
        print(f"Analyzing {self.nac_path} to discover hierarchical topological patterns...")

        for i, node in enumerate(self.parsed_nodes):
            name = self.id_to_canonical.get(node['A'], "")
            if name == "<OUTPUT>":
                self.op_names[i] = name
            elif not name.startswith("<"):
                self.op_names[i] = name

        for i, node in enumerate(self.parsed_nodes):
            if i not in self.op_names: continue
            for d in node['D']:
                if d != 0:
                    parent_idx = i + d
                    if parent_idx in self.op_names:
                        self.adj_out[parent_idx].append(i)
                        self.adj_in[i].append(parent_idx)

        self.next_node_id = len(self.parsed_nodes)
        self.synthetic_nodes: Dict[int, Dict] = {}
        self.macro_defs: Dict[int, Dict]      = {}
        self.next_l_idx    = 0
        self.loop_signatures: Dict = {}
        self.loop_defs: Dict[int, Dict] = {}
        b_idx = 0

        while True:
            blocks = self.find_complex_blocks(min_length=2)
            if not blocks: break
            blocks.sort(key=lambda b: (len(b['V0']), -len(b['maps'])))
            best = blocks[0]
            new_nodes = self._extract_macro(best, b_idx)
            b_idx += 1
            for loop_nodes in self._find_chains(new_nodes):
                self._collapse_loop(loop_nodes)

        print(f"Topological dependencies resolved.")
        print(f"Found {b_idx} unique macros and folded {self.next_l_idx} loops.")

        all_weight_names = [n.replace('.', '_') for n in self.param_id_to_name.values()]
        weight_const_defs, self._weight_name_to_expr = \
            self._build_weight_name_constants(all_weight_names)
        if weight_const_defs:
            print(f"Extracted {len(weight_const_defs)} weight-name prefix constants.")

        # --- ДОБАВИТЬ ЭТОТ БЛОК ---
        self.weight_nodes = set()
        self.global_vars = {}
        for i, node in enumerate(self.parsed_nodes):
            op_name = self.id_to_canonical.get(node['A'], "")
            if op_name == "<INPUT>":
                B, C = node['B'], node['C']
                if B == 1:
                    pname = self.param_id_to_name.get(C[1], f"param_{C[1]}").replace('.', '_')
                    wexpr = getattr(self, '_weight_name_to_expr', {}).get(pname, f'"{pname}"')
                    self.global_vars[i] = wexpr
                    self.weight_nodes.add(i)
                elif B == 3:
                    self.global_vars[i] = self._format_const(self.constants.get(C[1]))
                elif B == 2:
                    self.global_vars[i] = f"self.state_map[{C[1]}]"
        # --------------------------

        class_name = (os.path.basename(self.nac_path).split('.')[0]
                      .replace('-', '_').capitalize() + "Model")

        code = [
            f"# AUTO-GENERATED BY NAC COMPILER",
            f"# Source: {self.nac_path}",
            f"import numpy as np",
            f"try:",
            f"    from NAC_kernels import NacKernelBase",
            f"except ImportError:",
            f"    print('WARNING: NAC_kernels.py not found. Ops will fail.')",
            f"    NacKernelBase = object\n"
        ]
        if weight_const_defs:
            code.append("")
            code.append("# ── Weight name prefix constants (shared across all methods) ──")
            code.extend(weight_const_defs)
        code.append("")
        code.append(f"class {class_name}:")
        code.append(f"    # NOTE: self.weights keys are the full underscore-separated names.")
        code.append(f"    #       The P0, P1... constants above are reused to avoid duplication.\n")
        code.append(f"    def __init__(self, safetensors_path=None):")
        code.append(f"        self.ops = NacKernelBase()  # Initialize compute kernels")
        code.append(f"        self.weights = {{}}")
        code.append(f"        if safetensors_path:")
        code.append(f"            try:")
        code.append(f"                from safetensors.numpy import load_file")
        code.append(f"                raw_weights = load_file(safetensors_path)")
        code.append(f"                self.weights = {{k.replace('.', '_'): v for k, v in raw_weights.items()}}")
        code.append(f"                print(f'Loaded {{len(self.weights)}} parameters.')")
        code.append(f"            except ImportError:")
        code.append(f"                print('safetensors library not found.')")
        code.append("")
        for b in sorted(self.macro_defs.keys()):   code.append(self._build_macro_code(b))
        for l in sorted(self.loop_defs.keys()):    code.append(self._build_loop_code(l))
        code.append(self._build_forward_code())

        with open(output_file, 'w', encoding='utf-8') as fw:
            fw.write("\n".join(code) + "\n")
        print(f"Compilation successful! Code written to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NAC Compiler")
    parser.add_argument("nac_file", help="Path to input .nac file")
    parser.add_argument("out_file", nargs='?', help="Output .py file (optional)")
    parser.add_argument("--extract", metavar="DIR", help="Extract internal weights, tokenizer, MEP and generate test_execution.py in DIR")
    
    args = parser.parse_args()

    nac_file = args.nac_file
    out_file = args.out_file if args.out_file else nac_file.replace('.nac', '_compiled.py')

    compiler = NacCompiler(nac_file)
    compiler.load()
    
    if args.extract:
        py_module_name = os.path.basename(out_file).replace('.py', '')
        compiler.extract(args.extract, py_module_name)
        
    compiler.compile(out_file)