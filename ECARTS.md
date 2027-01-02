# SelectPFN · Why do the results differ from the paper?

In Table 1, the area under the precision–recall curve (AUPRC) measures how well the model ranks relevant variables. Higher scores indicate better rankings.

| Model | Training steps | AUPRC |
|---|---:|---:|
| Small-batch prototype | 4,000 | 0.6123 |
| Standard model in this reproduction | 80,000 | 0.7975 |
| Standard model in [the paper](https://arxiv.org/abs/2610.21950v1) | 80,000 | 0.754 |

**Why did the prototype score lower?** To keep training affordable, I used smaller batches and fewer steps. The prototype saw [24,332 training datasets compared with more than 10 million](output/budget/training.csv) for my standard model. I evaluated both on the [same 7,200 test datasets](analysis/gaps/training.csv).

**Why did my standard model score higher than the paper reports?** Design D accounts for [about three quarters of the gap](analysis/gaps/localization.csv). A separate network generates the response in this design. The paper describes how to sample the weights but does not give the values drawn. Some draws make the relevant variables easier to identify.

On 72 cases from design D, I held SelectPFN fixed and changed only the response network’s weights. AUPRC was **0.8071** with my original draw and averaged **0.7017** over [64 alternative draws](analysis/gaps/generator_summary.csv).

**What can I conclude?** Differences in simulation difficulty may explain part of the gap. The paper also leaves open [how to reproduce the random draws for each test dataset](METHODOLOGY.md#paired-data-and-seeds). The two studies used different data, so a higher score alone does not establish that my model is better.

<details>
<summary>In brief</summary>

The prototype used fewer updates and smaller batches to fit the compute budget. It scored 0.6123 AUPRC on the same 7,200 test datasets where my full-length run scored 0.7975. About three quarters of the gap between 0.7975 and the published 0.754 comes from design D. A separate network generates its response, and the paper omits the exact weights. Changing those weights while keeping SelectPFN fixed substantially changed the score. The two studies used different simulations, so the higher score alone does not establish that my model is better.

</details>
