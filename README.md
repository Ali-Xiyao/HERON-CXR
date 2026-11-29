# HERON-CXR

Core implementation for *Historical Report Grounding and Cross-Finding Posterior Coupling for Fine-Grained Progression Classification in Longitudinal Chest Radiographs*.

HERON grades the change in a target finding between two chest radiographs. For each finding, it compares the image pair, attends to relevant sentences from the prior report, and refines its prediction using the other predictions for the same study pair. The five outputs are ordered as Stable, Improved, Worse, New, and Resolved.

## From the paper to the code

| Paper component | Implementation | What to inspect |
| --- | --- | --- |
| Finding-conditioned image comparison | [FindingQuery, ResidualFiLM, PairFusion](model.py) | Both images share the finding-specific modulation and cross-attention weights. A missing prior uses learned patch and global embeddings. |
| Historical report grounding | [prior_key, FindingAddressedReport, HERON.forward](model.py) | Retrieve sentences by prior study ID. The finding embedding queries valid sentences. When the report is unavailable or every sentence is masked, the pooler returns a learned missing-report embedding. |
| Cross-finding posterior coupling | [PairFusion.decide](model.py) | Average the other rows’ base posteriors within each study pair, then apply a gated correction to the base logits. The gate starts at zero. A singleton keeps its base logits for any gate value. |
| Training objective | [progression_loss](objective.py) | Class-balanced focal loss plus 0.1 times the endpoint loss. For Stable rows the endpoint term penalizes disagreement between the two predicted presence probabilities. |

## Input and output

The implementation starts at the output of the frozen encoders. For the paper’s 416 × 416 configuration, the shared BioViL-T visual trunk uses output stride 16 and produces 676 patch tokens per image. The finding names and historical report sentences are embedded with the frozen BiomedCLIP text encoder.

| Input to `HERON.forward` | Shape | Meaning |
| --- | --- | --- |
| `current`, `prior` | (B, 676, 256) each | Visual patch embeddings. The global vector is the mean of each image’s tokens. |
| `finding_embedding` | (B, 512) | One target finding per row. |
| `prior_sentences`, `sentence_mask` | (B, S, 512), (B, S) | Padded embeddings of historical sentences and a Boolean valid-sentence mask. |
| `prior_image_available`, `prior_report_available` | (B,) each | Boolean availability indicators. The two inputs can be absent independently. |
| `pair` | (B,) | Equal integer values identify rows belonging to the same study pair. Keep all rows of a pair in the same batch to recover its full neighborhood. |

The returned `logits` have shape (B, 5). Apply softmax over the last dimension for the final posterior. The two endpoint logits have shape (B,) each. The trainable model has 3,153,708 parameters.

## Scope and license

This release contains the PyTorch implementation of the trainable fusion model and its objective for inspection alongside the paper. The frozen encoders are available from their publishers. [BioViL-T](https://huggingface.co/microsoft/BiomedVLP-BioViL-T) · [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)

The source code is distributed under the [MIT License](LICENSE). Access to the clinical datasets is governed separately by PhysioNet.
