# MLP Cache

MLP Cache stores small local predictors for the MLPs of a frozen Transformer. When
an MLP input falls in a region the cache has seen, a predictor answers instead of
the MLP. Otherwise, the original MLP runs. The model's weights do not change.

This repository is a minimal implementation of the method, for building and running
a cache. Trained Routers and tables for Qwen3.5-9B are on
[Hugging Face](https://huggingface.co/huzey/Qwen3.5-9B-MLP-Cache).

It does not reproduce the paper's experiments, and the Python runtime here is not
built for speed. See [Limits](#limits).

## Install

Requires Python 3.11 or newer. Running a real model requires a GPU.

```bash
pip install '.[model]'
```

Tested with PyTorch 2.13 and Transformers 5.12. Newer versions also work, but numerics can
differ slightly: on 30 questions with PyTorch 2.15 and Transformers 5.22, the total hit
count changed by 0.2%.

## Run a published cache

Each table set has all 32 layers and shares the same 64 Routers.

| `--budget` | Table | Error budget τ | Enabled predictor memory | Download |
| --- | --- | --- | --- | --- |
| 1 | `cache_1gib` | 0.001 | 17.77 GiB | 21.5 GiB |
| 4 | `cache_4gib` | 0.003 | 96.36 GiB | 111.6 GiB |

```bash
mlp-cache download --budget 1 --output cache
mlp-cache run --cache cache --table cache_1gib --image photo.jpg --question "What is in this image?"
```

The output has the answer and hit rates. Layers 0, 1, 3 and 31 stay uncached by
default, as in the paper. Use `--layers` to choose others.

From Python:

```python
from mlp_cache import attach
from mlp_cache.models import generate, load_model

model, processor = load_model("Qwen/Qwen3.5-9B")
with attach(model, "cache", table="cache_1gib") as handle:
    tokens = generate(model, processor, "What is in this image?", image="photo.jpg")
    print(processor.decode(tokens, skip_special_tokens=True))
    print(handle.stats()["combined"])
```

## Build your own cache

A build covers one layer. To build more layers, repeat the steps for each layer. One
layer with one million activations took about 30 minutes on one H100 and used about
90 GiB of host memory.

**1. Prepare questions.** Use a JSONL file with one `question` per line and an optional
`image`. This script writes one from public data:

```bash
pip install '.[data]'
python scripts/prepare_cauldron.py --questions 8000 --output data
```

**2. Capture activations.** This generates answers with the original model and records
one layer's MLP calls. One million rows take about 23 GiB.

```bash
mlp-cache capture --data data/questions.jsonl --layer 16 --rows 1000000 --output acts
```

**3. Build a table.** Choose one of two paths.

For Qwen3.5-9B, you can reuse a published Router and fit only the table:

```bash
mlp-cache download --budget 4 --layers 16 --output cache
mlp-cache build --activations acts --output my-cache \
  --router cache/routers/layer_16 \
  --support-from cache/cache_4gib/layer_16/manifest.json \
  --tau 0.003 --budget-gib 4
```

For another model or workload, leave out `--router` to train new Routers. This also
solves the graph-spectral coordinates:

```bash
mlp-cache build --activations acts --output my-cache --anchors 50000 --tau 0.003 --budget-gib 4
```

The build holds out 10% of the image groups and writes `report_layer_16.json` with the
hit rate and error on those rows. Attach the result like a published cache:

```bash
mlp-cache run --cache my-cache --image photo.jpg --question "What is in this image?"
```

### What to expect

A small build serves almost as many calls as the published tables and uses much less
memory, but its answers are less accurate.

We built layer 16 from about 1 million activations. The published tables used about 140
million. We tested all of them on the same activations, left out of the new builds.

| Table | Error limit (`--tau`) | Calls served by the table | Error on new data | Table size |
| --- | --- | --- | --- | --- |
| Published | 0.003 | 31.5% | 0.0027 | 3.93 GiB |
| New | 0.003 | 30.9% | 0.0052 | 0.29 GiB |
| New, stricter limit | 0.0015 | 22.7% | 0.0024 | 0.16 GiB |
| New, with newly trained Routers | 0.003 | 28.2% | 0.0049 | 0.27 GiB |

- **Calls served by the table:** the MLP does not run for these calls, so higher saves more
  computation.
- **Error on new data:** the residual NMSE, where lower is more accurate. Calls that the
  original MLP handles count as zero error.
- **Routers:** the first three rows use the published Router.

`--tau` limits the error on the data used for the build. With this little data, the error
on new data came out about 1.3 to 1.7 times higher. To stay under a limit on new data, set
`--tau` to about half of it.

## How it works

| Step | Code |
| --- | --- |
| Capture MLP inputs, outputs and residuals | [`build/activations.py`](src/mlp_cache/build/activations.py) |
| Pick anchors and solve the graph-spectral coordinates | [`build/spectral.py`](src/mlp_cache/build/spectral.py) |
| Train Routers on those coordinates | [`build/train_router.py`](src/mlp_cache/build/train_router.py) |
| Turn coordinate signs into a tree of candidate regions | [`build/tree.py`](src/mlp_cache/build/tree.py) |
| Fit predictors of rank 2, 4, 8, 16 and 32 | [`build/fit.py`](src/mlp_cache/build/fit.py) |
| Select regions and ranks under the budgets | [`build/select.py`](src/mlp_cache/build/select.py) |
| Refit, quantize to INT8 and measure | [`build/table_builder.py`](src/mlp_cache/build/table_builder.py) |
| Serve hits and fall back on misses | [`runtime.py`](src/mlp_cache/runtime.py) |

The table layout is in [docs/FORMAT.md](docs/FORMAT.md).

## Results reported in the paper

These numbers come from the paper, not from this code. They use Qwen3.5-9B with 28
cached layers, on MME-Coarse and MMStar-Coarse.

| Measure | τ = 0.001, 1 GiB/layer | τ = 0.003, 4 GiB/layer |
| --- | --- | --- |
| Share of MLP calls replaced | 8.48%, 7.39% | 27.67%, 24.09% |
| Accuracy change (points) | 0.00, −1.87 | −2.22, −0.93 |
| Predictor memory | 17.77 GiB | 96.36 GiB |
| Decode speed on A100 | 1.04× | 1.10× |
| Prefill speed on A100 | 0.91× | 0.89× |

## Limits

- **Speed:** the paper's timings used a separate native backend and optimized kernels,
  which are not in this repository. This runtime is for checking outputs and hit rates
  and may be slower than the original model.
- **Smaller builds:** this implementation uses fewer anchors and far fewer activations
  than the published tables, so its tables do not match them.
- **Models:** only Qwen3.5-9B has been tested. Another model needs its layers exposed in
  [`models.py`](src/mlp_cache/models.py).
- **Layer choice:** the paper selects layers with a separate search, which is not included.
  Pass the layers you want with `--layers`.

## Test

```bash
pip install '.[test]'
pytest
```

The tests run on the CPU and need no model. They build and serve a cache on a toy MLP.

## License

The code and the published Routers and tables use the [MIT license](LICENSE). The base
model and datasets keep their own licenses.
