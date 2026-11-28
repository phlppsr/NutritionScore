# Phase A verification

Phase A is complete. All 154 final ViT-H label PNGs passed verification against the test split, the original annotations and both result CSVs. SAM matched 305 of 661 ingredients (46.14%) at a mean matched IoU of 0.8214. The saved masks covered 44.78% of annotated food pixels, and 18 dishes had zero matches. [Full test report and visual examples](sam_test/report.md)

The alternate-mask evaluation path reproduced all 770 original-mask nutrient predictions across the 154 test dishes with the one-epoch M3-R wiring checkpoint. Both paths gave mean PMAE 97.69%. This checkpoint was trained on eight dishes to exercise the pipeline. The nutrition comparison with the original trained seeds belongs to Phase B.

| Check | Observed result |
|---|---|
| Ground-truth mask generation | All 154 saved PNGs had the original pixel values. All 661 annotated ingredients matched at IoU 1.0. |
| Dataset preprocessing | Mask tensors, ingredient class IDs, cropped area fractions, ingredient counts and whole-dish targets agreed on every test dish. |
| All-background input | Zero valid masks and zero ingredient contributions. The five dish predictions exactly equaled the residual head output. |
| Evaluation output | Same targets, predictions, complexity groups and metrics. Alternate-mask output also records the detected count. |
| Unsupported combinations | The dataset rejected hand-mask heights and B2 cutouts. The evaluator rejected B1 and B2 before loading weights. |
| Existing results | All six aggregate tables reproduced from 19 runs. The Markdown matched exactly and numerical CSV values agreed within 1e-12. |
| Paired comparisons | In-memory copies of seed 43 gave zero difference and zero-width bootstrap intervals against their originals for M1, M3 and M3-R. The B1 comparison used the shared seed. |
| Regression checks | The dataset, model and loss sanity commands passed, along with the matching, empty-candidate and overlap tests. |

[Two-dish ViT-B validation report and visual examples](sam_validation/report.md)

## Final generation settings

SAM ViT-H runs on the full-resolution RGB images in test split order with the default automatic mask generator. Greedy one-to-one matching uses IoU ≥ 0.5. Larger accepted masks are painted first. The CSVs record the labels that survive overlap resolution. Ingredient classes come from the annotations, and unmatched SAM candidates are discarded.

The checkpoint is Meta's sam_vit_h_4b8939.pth. Its SHA-256 is a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e.

## Reproducing the full run

The completed masks for Phase B are in `features/sam`. The commands below document how to reproduce them from the repository root.

```powershell
.\.venv\Scripts\python.exe -m scripts.sam_masks --split test --source sam --model-type vit_h --checkpoint checkpoints/sam_vit_h_4b8939.pth --out features/sam
if ($LASTEXITCODE -eq 0) {
    .\.venv\Scripts\python.exe -m analysis.sam_outline_report features/sam --title "SAM ViT-H test outlines" --split test --out docs/sam_test
}
```

The first command generates the reusable label maps and both CSVs. The second verifies all 154 outputs and writes the detection, overlap and pixel-coverage results with example figures to docs/sam_test/report.md.
