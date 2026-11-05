# Cache format

A cache directory holds Routers and one or more sets of tables. Published
caches and caches you build share this layout.

```
cache-dir/
  SHA256SUMS                    published caches only: checksums of all files
  configs/paper.json            published caches only: enabled layers
  routers/layer_16/
    other.safetensors           FP32 weights
    vision.safetensors
    manifest.json
  cache_1gib/layer_16/          or cache/layer_16 for a table you build
    payload.bin
    control.npz
    manifest.json
```

## Address

The address of a row has 128 bits: the modality bit (1 for Vision) followed by
the signs of the 127 Router coordinates, where a coordinate at or above zero is
1. A table entry is a prefix of this address, with a depth from 24 to 128. Entries
never overlap, so a row matches at most one.

## Router

Input: an MLP input vector. Output: 127 scaled coordinates and one support score.
The architecture is one SwiGLU layer with hidden width 512. Run it in BF16.

`spectral_scale_to_unit_std` in `manifest.json` is what the raw eigenvector
coordinates were multiplied by during training. Router outputs are already scaled.

## control.npz

One row per entry, sorted by address.

| Key | Shape and type | Meaning |
| --- | --- | --- |
| `prefix_hi`, `prefix_lo` | `[n]` uint64 | Prefix bits; bits past `depth` are 0 |
| `depth` | `[n]` int16 | Prefix length in bits |
| `rank` | `[n]` int16 | Number of selected coordinates |
| `coordinates` | `[n, 32]` int16 | Selected coordinates, 0 to 126, in selection order |
| `support_min`, `support_max` | `[n, 32]` float32 | Fitted range of each selected coordinate |
| `offset`, `bytes` | `[n]` int64 | Location of the predictor in `payload.bin` |

Only the first `rank` values of `coordinates` and the support arrays are used.

## payload.bin

A rank-r predictor stores r + 1 vectors. The first is the intercept. Each vector
holds one INT8 code per output followed by one little-endian FP16 scale per block
of 128 outputs. With 4,096 outputs, a vector takes 4,160 bytes.

```
value[block][i] = code[block][i] * scale[block]
output = intercept + selected_scores @ weights     # computed in FP32
```

## Serving a row

1. Run the Router of the row's modality.
2. Fall back if the input or any coordinate is not finite.
3. Fall back if the support score is below the class threshold in `learned_gate`.
4. Look up the address. Fall back if no entry matches.
5. Scale each selected coordinate's fitted range about its midpoint by the support
   width (`support_tau`, default 1.25). Fall back if any coordinate is outside.
6. Reconstruct the output. Fall back if it is not finite.

Fallback runs the original MLP.

## manifest.json

The field names below are kept for compatibility with the published tables.

| Field | Meaning |
| --- | --- |
| `layer` | Layer index, starting at 0 |
| `gate` | Error budget τ |
| `budget_gib` | Predictor memory budget per layer |
| `support_tau` | Support width α |
| `learned_gate` | Support score thresholds per class |
| `serialized_cpu_bytes` | Size of `payload.bin` |
| `payload_sha256`, `control_sha256` | File checksums |
| `output_size` | Output dimension; assumed to be 4096 when absent |
