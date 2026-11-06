# Shared components

Episode linkage, fixed feature/text contracts, and shared model architecture components.

These are the canonical, byte-preserved distribution sources. Use the [workflow launcher](../../tools/run_workflow.py) rather than running a relocated research file directly: file-relative imports, roots, and source signatures still use the original layout. The launcher prepares that layout before starting a researcher-selected workflow.

| Source | Existing role |
|---|---|
| [p0_aggregate_audit.py](p0_aggregate_audit.py) | Episode-linkage aggregate audit helpers |
| [p0_episode.py](p0_episode.py) | Patient-plus-surgery episode identity, event linkage, and patient-group split safeguards |
| [p3_stage2_feature_contract_v3_1.py](p3_stage2_feature_contract_v3_1.py) | Fixed structured-feature and surgery-group/POD contracts |
| [p3_stage3_fusion_models.py](p3_stage3_fusion_models.py) | Separate structured-GRU and nursing-Transformer wrappers and fusion components |
| [p3_stage3_gru_klue_model.py](p3_stage3_gru_klue_model.py) | Shared GRU model components, model configuration, and KLUE encoder loader |
| [p3_stage3_text_contract_v3_1.py](p3_stage3_text_contract_v3_1.py) | Text-input policy and episode/record contracts |
| [p3_stage3_transformer_model.py](p3_stage3_transformer_model.py) | Shared causal POD-Transformer model components |

Real-data execution belongs to the researcher. This directory contains no patient inputs, trained weights, or research outputs. Reused historical modules are dependencies; listing them does not mean that every model is trained or that every standalone historical command is supported by this distribution.

See the [source map](../README.md), [layout and compatibility guide](../../docs/SOURCE_LAYOUT.md), and [research commands](../../docs/RESEARCH_WORKFLOW.md).
