# External sparse-attention method survey (§4.6)

Scratch notes feeding reports/phase0/REPORT.md's baseline-harness survey
table. All repo locations/commits/licenses verified against the GitHub
API on 2026-11-26.

| Method | Repo | Commit | License | Supported models | Integration status |
|---|---|---|---|---|---|
| HashAttention | skylight-org/skylight-research (moved from `xAlg-ai/sparse-attention-hub` -> `skylight-org/sparse-attention-hub` -> renamed) | 00e0fbc858f98dd03c5d7606ac6b667abcb16b70 | MIT (per `pyproject.toml`; GitHub's license API misreported Apache-2.0) | Llama-3.1-8B (released weights), others via training | Not integrated: needs `ray` (new dep) + the released HAT weight file + gated Llama-3.1-8B access (HF_TOKEN never supplied this session) |
| vAttention | same hub repo | same | MIT | Hub's supported model list (Llama/Qwen families) | Not integrated |
| MagicPIG | same hub repo | same | MIT | Hub's supported model list | Not integrated |
| Double Sparsity | same hub repo | same | MIT | Hub's supported model list | Not integrated |
| ParisKV | amy-77/ParisKV | (unpinned; repo pre-release companion to ICML'26 paper, see sgl-project/sglang#27652) | none detected (no LICENSE file) | SGLang-integrated models | Not integrated; code appears to be a research prototype (`cache_hub/`) rather than a packaged library |
| LessIsMore | DerrickYLJ/LessIsMore | (pin at clone time; last push 2025-09-12) | Apache-2.0 | Llama/Qwen reasoning models | Not integrated |
| DELTA | hoenza/DELTA | (pin at clone time; last push 2026-05-14) | Apache-2.0 | Reasoning models (tested on AIME/GPQA) | Not integrated |
| SeerAttention-R | microsoft/SeerAttention | (pin at clone time; last push 2026-07-10) | MIT | Qwen/Llama via self-distilled gating | Not integrated |
| TokenButler | abdelfattah-lab/TokenButler | (pin at clone time; last push 2026-05-12) | Apache-2.0 | Llama/Qwen/Mistral family | Not integrated |
| BinaryPC | yudaohai666/BPC | (pin at clone time; last push 2026-09-13) | none detected (no LICENSE file) | Multiple model families (paper claims) | Not integrated |

## Why no adapters were written this session

Phase 0's time/compute budget went to: environment+capture-backend
correctness (required, blocking everything else), native selectors +
offline replay engine (required), profiling (required), and one working
end-to-end pilot (generation -> capture -> trace bank -> can replay).
Writing thin adapters for `sparse-attention-hub`'s HashAttention/
vAttention/MagicPIG/Double Sparsity maskers against the `Selector`
interface, and evaluating the remaining six methods for integration
feasibility, is recorded as the first concrete Phase 1 task (see
REPORT.md "Recommendations for Phase 1"). The brief explicitly allows
"unfinished integrations ... document them."
