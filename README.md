# 🩻 HERON-CXR

Core implementation for *Historical Report Grounding and Cross-Finding Posterior Coupling for Fine-Grained Progression Classification in Longitudinal Chest Radiographs*.

HERON grades the change in a target finding between two chest radiographs. For each finding, it compares the image pair, attends to relevant sentences from the prior report, and refines its prediction using the other predictions for the same study pair. The five outputs are ordered as Stable, Improved, Worse, New, and Resolved.

## 🧭 Read the implementation

| Paper step | Source | What to look for |
| --- | --- | --- |
| Build the five-class target | [Label construction](data/labels.py) and [ontology](data/ontology.py) | Explicit absence at one endpoint can refine Worse to New or Improved to Resolved. Conflicting comparison directions trigger abstention. |
| Prepare a longitudinal comparison | [Historical reports](data/reports.py) and [study pairs](data/study_pairs.py) | Retrieve the prior report by study ID, extract its Findings and Impression sections, and pad valid sentences. The batch sampler keeps each study pair together, including when it shuffles groups. |
| Encode the evidence | [Visual encoder](encoders/visual.py) and [text encoder](encoders/text.py) | The same frozen BioViL-T trunk encodes both radiographs. Frozen BiomedCLIP supplies a finding-name embedding and one embedding per prior-report sentence. |
| Compare images and ground the report | [FindingQuery, ResidualFiLM, FindingAddressedReport, and PairFusion](model.py) | The two image grids share finding-specific modulation and bidirectional attention. A finding queries the valid report sentences, and the resulting context enters the classification head. |
| Couple progression predictions | [PairFusion.decide](model.py) | Each row receives the mean base posterior of the other rows in its study pair. The correction starts at zero. A singleton retains its base logits for any gate value. |
| Supervise progression and endpoints | [Training objective](objective.py) | Combine class-balanced focal loss with 0.1 times the endpoint loss. Stable rows penalize disagreement between endpoint presence probabilities. |
| Score predictions and estimate uncertainty | [Classification metrics](evaluation/metrics.py), [posterior evaluation](evaluation/posterior.py), and [resampling](evaluation/resampling.py) | Inspect five-class macro-F1, cross-fitted temperature scaling, fixed-bin ECE, risk–coverage and paired patient-level bootstrap intervals. |

## 🔄 Input and output

The trainable model accepts features produced by the frozen encoders. For the paper’s 416 × 416 configuration, the shared BioViL-T visual trunk uses output stride 16 and produces 676 patch tokens per image. The finding names and historical report sentences are embedded with the frozen BiomedCLIP text encoder.

| Input to `HERON.forward` | Shape | Meaning |
| --- | --- | --- |
| `current`, `prior` | (B, 676, 256) each | Visual patch embeddings. The global vector is the mean of each image’s tokens. |
| `finding_embedding` | (B, 512) | One target finding per row. |
| `prior_sentences`, `sentence_mask` | (B, S, 512), (B, S) | Padded embeddings of historical sentences and a Boolean valid-sentence mask. |
| `prior_image_available`, `prior_report_available` | (B,) each | Boolean availability indicators. The two inputs can be absent independently. |
| `pair` | (B,) | Equal integer values identify rows belonging to the same study pair. Keep all rows of a pair in the same batch to recover its full neighborhood. |

The returned `logits` have shape (B, 5). Apply softmax over the last dimension for the final posterior. The two endpoint logits have shape (B,) each. The trainable model has 3,153,708 parameters.

## 🧪 Verify with synthetic inputs

From the repository root, run the CPU checks with Python, PyTorch, torchvision, NumPy, pytest, and scikit-learn installed.

```bash
python -m pytest -q tests
```

The [model tests](tests/test_model.py) check the 416-pixel visual grid, compare the posterior correction against a hand-computed neighbor mean, and backpropagate through the objective. The [input tests](tests/test_inputs.py) exercise historical report lookup and whole-pair batching. The [statistics tests](tests/test_statistics.py) check patient separation across calibration folds and paired resampling. All fixtures are synthetic.

To inspect an output directly, start a Python session in the repository root. Each row below represents one finding. Rows 0 and 1 share a study pair; row 2 is a singleton.

```python
import torch
from model import HERON

torch.manual_seed(17)
model = HERON().eval()
with torch.inference_mode():
    output = model(
        current=torch.randn(3, 676, 256),
        prior=torch.randn(3, 676, 256),
        finding_embedding=torch.randn(3, 512),
        prior_sentences=torch.randn(3, 2, 512),
        sentence_mask=torch.tensor([[True, True], [True, True], [False, False]]),
        prior_image_available=torch.tensor([True, True, True]),
        prior_report_available=torch.tensor([True, True, False]),
        pair=torch.tensor([0, 0, 1]),
    )
    print(output.logits.softmax(dim=-1).shape)  # torch.Size([3, 5])
```

## 📦 Weights, data, and license

For the published visual geometry use `load_trunk(path, output_stride=16)` with the BioViL-T image checkpoint. The loader verifies the checkpoint hash and freezes the encoder. The text helpers take the frozen BiomedCLIP model and its tokenizer. The example above uses randomly initialized fusion weights for inspecting the computation. [BioViL-T weights](https://huggingface.co/microsoft/BiomedVLP-BioViL-T) · [BiomedCLIP weights](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)

The source code is distributed under the [MIT License](LICENSE). Access to the clinical datasets is governed separately by PhysioNet.
