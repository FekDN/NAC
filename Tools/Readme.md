# NAC Inspection Tools

Five utilities for examining compiled `.nac` model files.

---

## NAC_info.py — File Inspector

Prints the complete structure of a `.nac` file: header fields, all sections, parameter list, tensor shapes, embedded resources, and tokenizer manifest (if present).

```bash
python NAC_info.py <model.nac>
```

**Output includes:**
- Format version, quantization method, weight storage location
- I/O counts, `d_model`
- Section offsets table (MMAP, OPS, CMAP, CNST, PERM, DATA, PROC, ORCH, RSRC)
- All parameter names and IDs
- Internally stored tensor shapes, dtypes, and sizes
- Embedded resource files (vocab, merges, etc.)
- Disassembled TISA tokenizer manifest (requires `TISA_tokenizer.py`)

**Dependencies:** `NAC_kernels.py` (optional), `TISA_tokenizer.py` (optional, for PROC section)

---

## NAC_reconstructor.py — Decompiler

Reconstructs the computation graph from a `.nac` file into a human-readable pseudo-code listing. Each instruction is shown as a named variable assignment, with full argument resolution and optional memory map annotations.

```bash
python NAC_reconstructor.py <model.nac>
python NAC_reconstructor.py -m <model.nac>     # include MMAP schedule annotations
python NAC_reconstructor.py --mmap <model.nac>
```

**Output format:**
```
v0  = user_input(name='input_ids')
v1  = load_param(name='embeddings.weight', shape=[30522, 768], dtype=float16)
v2  = aten.embedding(v1, v0, 0, False, False)
v3  = aten.layer_norm(v2, [768], v4, v5, 1e-12)
...
return v147
```

With `-m`, each line gains a MMAP annotation:
```
v43 = aten.relu(v42)   FREE -> 26, SAVE_RESULT -> 43, PRELOAD -> 44
```

**Dependencies:** `NAC_kernels.py` (optional)

---

## NAC_weights.py — Weights Manager

A universal utility for extracting and injecting model weights between `.nac` containers and standard `.safetensors` files. It dynamically updates the binary geometry of the `.nac` file in-place and fully preserves quantization metadata.

```bash
# Extract internal weights into a single .safetensors file
python NAC_weights.py extract <model.nac>

# Extract and split weights into multiple shards (e.g., for GitHub upload limits)
python NAC_weights.py extract <model.nac> --shards 3

# Inject external .safetensors (auto-discovered) back into the .nac file
python NAC_weights.py inject <model.nac>
```

**Key Features:**
- **In-place Optimization:** Extracts weights to make the `.nac` file lightweight for inference, recalculating the binary section offsets automatically.
- **Auto-Discovery & Sharding:** The `inject` command automatically finds and merges `model.safetensors` or `model-00001-of-00003.safetensors` shards. External files are safely cleaned up after successful injection.
- **Quantization Awareness:** Fully preserves custom NAC quantization formats (`INT8_TENSOR`, `INT8_CHANNEL`, `BLOCK_FP8`) by storing native `int8` tensors alongside serialized JSON metadata (`nac_quant_meta`) inside the `.safetensors` header.
- **Strict Validation:** Validates tensor shapes during injection against the expected NAC geometry to prevent `reshape` errors and guarantee runtime stability.

**Dependencies:** `torch`, `safetensors` (`pip install torch safetensors`)

---

## NAC_graph.py — Interactive Graph Viewer

Launches a local web server and opens an interactive computation graph visualization in the browser. Nodes are laid out in execution order (left → right). Weight tensors cluster above their consuming op; scalar constants cluster below.

```bash
python NAC_graph.py <model.nac>
python NAC_graph.py <model.nac> --port 8080
python NAC_graph.py <model.nac> --no-browser   # start server without opening browser
```

Default URL: **http://127.0.0.1:5050**

**Node types:**

| Shape | Colour | Meaning |
|-------|--------|---------|
| Pentagon `▶` | green | User input |
| Pentagon `▶` | cyan | Model output |
| Rectangle | orange | Weight tensor (param) |
| Diamond | grey-blue | Scalar constant |
| Circle | purple / pink / teal / … | Operation (colour = op group) |
| Dashed rect | red | Control flow |

**Controls:**

| Control | Action |
|---------|--------|
| Scroll | Zoom in / out |
| Drag background | Pan |
| Drag node | Move node permanently |
| Click node | Highlight node and its direct connections; click again to reset |
| `weights` button | Show / hide weight tensor nodes and their edges |
| `consts` button | Show / hide scalar constant nodes and their edges |
| `fit` button | Zoom to fit all visible nodes |
| `reset` button | Restore all nodes to computed layout positions |
| Search box | Dim all nodes whose name does not match the query |

**Dependencies:** `flask` (`pip install flask`), `NAC_kernels.py` (optional)

---

## NAC_miner.py — Pattern & Motif Discovery

Performs topological analysis ("comparative genomics") on the `.nac` computation graph. It systematically mines the binary file to extract fundamental building blocks, skip-connections, and repeating subgraphs from both the Inference (OPS) and Training (TRNG) graphs.

```bash
python NAC_miner.py <model.nac>
```

**Output Levels:**
- **Level 1 (Linear N-Grams):** Frequent sequential operations.
- **Level 2 (Strict Closed Chains):** Diamonds and skip-connections with junction indexing.
- **Level 3 (Compressed Macro-Blocks):** Hierarchical view of the graph.
- **Level 4 (Maximal Exact Topology):** Extracts the largest, non-overlapping repeating subgraphs (e.g., full Transformer layers or ResNet blocks). It isolates constants (e.g., `layer_norm([768])`), parallel branches (e.g., `3 * (linear -> view -> transpose)`), and inter-block connections (`[inX]`, `[outX]`).
- **Level 5 (Training Graph Subgraphs):** If a TRNG section exists, analyzes the backward pass. Features cross-graph tags (e.g., `[train1]`) linking saved forward activations to their backward gradient consumers.

**Dependencies:** `NAC_kernels.py` (optional but highly recommended)

---

## NAC_pattern_graph.py — Interactive Pattern Visualizer

A companion tool for `NAC_miner.py`. It runs a local web server to visually render the complex subgraphs (Level 4 and 5) mined from the model into an interactive, left-to-right Directed Acyclic Graph (DAG). 

```bash
python NAC_pattern_graph.py
```

Default URL: **http://127.0.0.1:5051**

**Workflow:**
1. Run `NAC_miner.py` in your terminal.
2. Copy a complete block from the **Level 4** or **Level 5** output (including the header, e.g., `[12 TIMES] Maximal Repeating Subgraph: ...`).
3. Paste it into the textarea in the web UI.
4. Click **"Render Graph"**.

**Key Features:**
- **Fold / Unfold:** By default, it displays the single folded architectural block with its exposed inputs/outputs. Clicking "Unfold: ON" clones the block `N TIMES` and physically stitches the pipeline together, connecting `[outX]` ports of one block to the `[inX]` ports of the next via dashed red lines.
- **Constant & Tag Extraction:** Renders constants `([768])` and cross-graph tags `[trainX]` directly onto the nodes.
- **Physics Engine:** Nodes can be pinned by dragging them. Double-click a pinned node to release it.
- **Untangle:** Blasts nodes apart with a strong repulsive force to resolve overlaps.
- **Reset Layout:** Instantly recalculates the strict left-to-right topological layout.

**Dependencies:** `flask` (`pip install flask`)

---

## Common Notes

All inspection tools work on any `.nac` file regardless of whether weights are stored internally or in an external `.safetensors` file. `NAC_kernels.py` is optional but recommended — without it, standard NAC operation IDs will not be resolved to their canonical string names.
