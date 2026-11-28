# SAM ViT-B validation check

The generator found **0 of 2 annotated ingredients (0.00%)** across 2 dishes. 2 dishes had zero matches.

| Measure | Result |
|---|---:|
| Mean IoU of accepted candidates before overlap resolution | Undefined (no matches) |
| Annotated food pixels covered | 0 / 27,615 (0.00%) |
| Extra pixels outside annotated food, as a share of annotated food area | 0 (0.00%) |
| Mean candidates per dish | 33.0 |
| Mean processing time per dish, excluding model startup | 21.96 s |

Ingredient names come from the human annotations. Each ingredient and candidate can be paired once at IoU 0.5 or higher. Unmatched candidates are discarded. Coverage and extra pixels are measured on the saved label maps.

## Largest missed ingredient by annotated area

dish_1557861697, squash_eggplant (label 1). The annotation covers 13,873 pixels. The saved outline covers 0 pixels. No outline survived matching for this ingredient.

![Largest missed ingredient by annotated area for squash_eggplant](example_1.png)

## Second validation example

dish_1557863012, cucumber (label 1). The annotation covers 13,742 pixels. The saved outline covers 0 pixels. No outline survived matching for this ingredient.

![Second validation example for cucumber](example_2.png)

## What the validation outlines show

On the squash/eggplant dish, the best candidate covered 99.94% of the human annotation. Its excess area brought IoU down to 0.258. On the cucumber dish, the best candidate covered 31.90% of the annotated pixels and reached an IoU of 0.319.

For a positive example, the next two validation photos were examined in split order with the same settings. The first accepted outline was bacon in dish_1558028057, with IoU 0.9711. Its outline covers 18,352 pixels and the human annotation covers 18,856. The two-dish statistics above use only the original validation pair.

![Bacon with the annotated and ViT-B outlines](additional_match.png)
