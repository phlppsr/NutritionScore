# SAM ViT-H test outlines

The generator found **305 of 661 annotated ingredients (46.14%)** across 154 dishes. 18 dishes had zero matches.

| Measure | Result |
|---|---:|
| Mean IoU of accepted candidates before overlap resolution | 0.8214 |
| Annotated food pixels covered | 4,796,822 / 10,711,118 (44.78%) |
| Extra pixels outside annotated food, as a share of annotated food area | 27,880 (0.26%) |
| Mean candidates per dish | 76.1 |
| Mean processing time per dish, excluding model startup | 6.45 s |

Ingredient names come from the human annotations. Each ingredient and candidate can be paired once at IoU 0.5 or higher. Unmatched candidates are discarded. Coverage and extra pixels are measured on the saved label maps.

## Highest-IoU match

dish_1558725829, fruit_tree (label 2). The annotation covers 13,439 pixels. The saved outline covers 13,253 pixels. Candidate IoU was 0.9829.

![Highest-IoU match for fruit_tree](example_1.png)

## Largest missed ingredient by annotated area

dish_1566920339, egg_whites (label 1). The annotation covers 98,798 pixels. The saved outline covers 0 pixels. No outline survived matching for this ingredient.

![Largest missed ingredient by annotated area for egg_whites](example_2.png)
