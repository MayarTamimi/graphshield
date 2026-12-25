# GraphShield

IoT intrusion detection on TON_IoT: cleaned flows are turned into per-hour
device-communication graphs and exported as PyTorch Geometric `Data` objects for
GNN training/evaluation.

## Repository layout

- `IOT_backend/src/preprocessing/` - `loader.py` reads raw CSVs, `cleaning.py`
  cleans and fixes dtypes, `inspection.py` checks dataset quality.
- `IOT_backend/src/splitting/` - window-level campaign split with gap enforcement.
- `IOT_backend/src/graph/` - graph construction pipeline:
  - `schema.py` - feature/target column schema and IP classification.
  - `windows.py` - 1-hour UTC window assignment and validation.
  - `edges.py` - DuckDB flow-to-edge aggregation, filtering, self-loop removal.
  - `nodes.py` - per-window node features and suspicion labels.
  - `features.py` - train-only encoder fitting and feature encoding.
  - `pyg_export.py` - per-window PyG `Data` export with reverse edges.
  - `builder.py` - full pipeline orchestrator and manifest writer.
- `IOT_backend/tests/` - preprocessing tests, `test_graph.py` (28 graph tests)
  and `test_splitting.py` (3 window-split tests).

## Environment

Python 3.13 with dependencies in `IOT_backend/requirements.txt`:

```powershell
cd IOT_backend
python -m pip install -r requirements.txt
```

`torch` is pinned to `>=2.6,<2.16` because `torch 2.16` removed
`torch.jit.script`, which `torch-geometric` still relies on.

## Graph pipeline

Input is `IOT_backend/data/splits/{train,val,test}.parquet` produced by the
splitting pipeline. Run everything from `IOT_backend`:

```powershell
$env:PYTHONPATH='src'
python -m graph.builder                 # full end-to-end pipeline and manifest
```

Individual stages (each can also be run standalone):

```powershell
python -m graph.windows                 # window summary/validation
python -m graph.edges                   # edge tables per split
python -m graph.nodes                   # node tables per split
python -m graph.features                # fit train encoder + encode tables
python -m graph.pyg_export              # export PyG graphs and pyg_report.json
```

Outputs under `IOT_backend/data/graphs/` (git-ignored except
`edge_tables/edge_report.json`, `node_tables/node_report.json` and
`graph_manifest.json`, which are tracked):

| Path | Contents |
| --- | --- |
| `edge_tables/{split}.parquet`, `edge_report.json` | directed aggregated edges per window |
| `node_tables/{split}.parquet`, `node_report.json` | per-window device nodes, features, `y` |
| `encoders.json`, `feature_report.json` | train-only vocab + standardization stats |
| `pyg/{split}/*.pt`, `pyg_report.json` | one PyG graph file per window |
| `graph_manifest.json`, `pipeline_report.json` | graph index, counts, all validation checks |

### Splitting

Splits are written from cleaned flows by the splitting pipeline (run from
`IOT_backend` with `PYTHONPATH=src`):

```powershell
python -m splitting.segments            # build campaign segment manifest
python -m splitting.split               # write window-level splits + split_report.json
```

Options: `--window 1h` (default), `--gap "1 hour"` (default minimum gap between
test and train/val windows), `--bridge-gap "10 minutes"` (default gap for
merging continuous campaigns across files), `--val-fraction 0.15`.

- Each complete `(source_file, UTC hour)` window is assigned wholly to one
  split (`train`, `val`, or `test`), never divided row by row. Window duration
  is `1h` in UTC.
- Attack campaigns are merged same-type segments whose gap is at most
  `bridge_gap`, including continuous attacks spanning consecutive capture files
  (injection across files 11+12 and backdoor across files 22+23 each become one
  campaign). A type with a single campaign is kept whole in test; with multiple
  campaigns, earliest goes to train, latest to test, and intermediates to val.
  Val is carved from the tail windows of train campaigns (15% by default).
- Normal-only baseline windows are time-partitioned per file into 70% train,
  15% val, 15% test with gap windows dropped at the boundaries. Any non-test
  window within `gap` of a test window is also dropped.
- Public IPs are retained as external context nodes (for example
  `3.122.49.24`); only loopback, broadcast, multicast, link-local, reserved,
  invalid/non-IPv4 addresses, and self-loops are excluded.
- Current TON_IoT output: 120 file-hour windows -> 44 train / 12 val / 61 test
  (3 gap windows dropped, 35,486 flows), 6,412,166 flows split into 1,711,756
  train / 1,253,782 val / 3,446,628 test. Minimum train-test and val-test window
  gaps are 3,600 s.

### Graph definition

- One graph per `{split}:{source_file}:{UTC hour}` window (`1h` default,
  `--window` configurable).
- Nodes are flow endpoints. LAN devices (`192.168.1.0/24`) are monitored
  (`is_internal=1`); external peers are context nodes. Loopback, broadcast,
  multicast, reserved, invalid/non-IPv4 addresses and self-loops are excluded.
- Node features (10): `in_degree`, `out_degree`, `unique_peers`, `flow_count`,
  `src_bytes_total`, `dst_bytes_total`, `src_pkts_total`, `dst_pkts_total`,
  `mean_duration`, `is_internal`.
- Edge features (15, encoded): 12 numeric aggregates (`flow_count`,
  `src_bytes_sum/mean`, `dst_bytes_sum/mean`, `src_pkts_sum/mean`,
  `dst_pkts_sum/mean`, `missed_bytes_sum`, `duration_mean/max`) plus indexed
  categoricals `proto`, `conn_state`, `service` (missing service token is
  `missing`, unseen tokens map to `other`).
- Node target `y=1` means **Suspicious**, `y=0` means Normal. A device is
  Suspicious in a window if (a) it is a documented TON_IoT attacker
  (`192.168.1.30`-`192.168.1.39`) that sent at least one attack flow, or (b) it
  sent at least 10 attack flows that form at least 50% of its outgoing flows.
  TON_IoT also labels a victim's replies as attacks, so victims that only reply
  stay Normal, while compromised devices (for example `192.168.1.193` in the
  backdoor campaign) are Suspicious. This rule is pending supervisor approval;
  the constants are in `schema.py`. `edge_label` (max flow label) is kept as an
  auxiliary target. Labels and attack types are never input features.
- Encoders are fit on the training split only; numeric features are compressed
  with `log1p` and then z-scored (constant features use `std=1`), and
  categoricals are integer-indexed.
- The integer codes of `proto`, `conn_state` and `service` have no order. The
  model must embed or one-hot them, never use them as plain numbers. Their
  column positions and vocabulary sizes are in `graph_manifest.json` under
  `categorical_edge_features`.
- External nodes are context only: compute the loss and all metrics on
  `internal_mask`.
- Reverse edges are appended at export: each window has `E` forward directed
  edges followed by `E` reversed edges; the last `edge_attr` column is the
  binary `is_reverse` flag (16 edge features total).

### PyG graph fields

Each `Data` object contains:

- `x`: `[N, 10]` float node features
- `edge_index`: `[2, 2E]` long, forward edges then reverse edges
- `edge_attr`: `[2E, 16]` float edge features (last column `is_reverse`)
- `y`: `[N]` float suspicion labels
- `edge_label`: `[2E]` long auxiliary edge labels (copied to reverse edges)
- `internal_mask`: `[N]` bool LAN-device mask
- `global_ip`: list of `N` IP strings (node index to IP)
- `attack_type`: list of `N` strings (`""` for normal nodes)
- `window_key`, `split`, `source_file`, `window_start_iso`: window metadata

Load files with `torch.load(path, weights_only=False)`.

## Tests

```powershell
cd IOT_backend
python -m unittest discover -s tests -v
```

## Design notes

- Split is window-based rather than device-based: each complete
  `(source_file, UTC hour)` window belongs to one split, continuous attack
  campaigns stay unsplit across train/test, and a gap separates test windows
  from train/val windows. Window keys include the split so no graph mixes
  splits.
- `failed_connection_ratio` is intentionally excluded from features (kept only
  as an illustrative analysis metric).
- Planned GAT (Chapter 4): several attention heads in the first layer (number to
  be selected on validation data) and a single head in the last layer. Averaging
  several heads in the last layer is an optional comparison.
- A rule-based detector is deferred and not a blocker for the graph pipeline.
