# What Does WSI-LLaVA Actually Look At?

Tracing information flow from whole slide images to generated pathology reports.

WSI-LLaVA is a multimodal model that looks at a whole slide image (WSI) and writes a
pathology report. We wanted to know how much it really uses the slide while writing,
and how much it simply follows the text it has already produced. To find out, we adapted
[FG-TRACER](https://github.com/AImageLab-zip/FG-TRACER), a causal attention-masking
method, to [WSI-LLaVA](https://github.com/XinhengLyu/WSI-LLaVA) and applied it to all 23
breast cancer (TCGA-BRCA) report-generation test samples.

Course project for AI in Bioinformatics, Università degli Studi di Modena e Reggio Emilia.
Full write-up: [report](report/main.pdf), [slides](report/slides.pdf).

## Method in short

While the model generates a report, we block one attention channel at a time inside a
window of k = 9 consecutive layers, and measure how much the probability of the generated
text drops. The four channels are image-to-last, text-to-last, last-to-last and
image-to-text. Repeating this for every window position gives a layer-by-layer picture of
where the model takes its information from. We also repeat the measure for every single
token, to see which words depend on the slide.

## Main findings

1. **At the level of the whole report, the text dominates.** Blocking the flow from the
   preceding text to the last token lowers the output probability by 93% on average
   across the 32 layers, while blocking the slide has a small effect.
2. **The slide matters at the diagnostic words.** Token by token, terms that carry
   morphological content depend strongly on the WSI (up to -60% for *solid*), while
   structural words almost never do.
3. **The reports are strongly templated.** Most words can be predicted from the template
   alone, which dilutes the WSI effect in the report-level average. Aggregate measures can
   therefore understate how much the model depends on the image.
4. **The findings hold across window sizes.** A partial ablation over the window size
   found both headline findings stable at k = 3, 9 and 15.

![Mean information flow per layer](report/fig/brca_information_flow_mean.png)

## Repository layout

```
report/
  main.pdf                  the report
  slides.pdf                presentation
  fig/                      figures produced by the analysis scripts
  scripts/                  analysis and plotting scripts (make_all_figures.py runs them all)
code/
  WSI-LLaVA/WSI_LLAVA/      files we added to or changed in WSI-LLaVA
    generation_with_attention_blocking.py
    llava/model/            model files with the attention-blocking forward pass
    tracing_information_flow/   tracing, validation and word-analysis scripts
  cluster_scripts/          SLURM scripts used for the runs, and requirements_clean.txt
```

## Data

The generated reports, the diagnostic-feature annotations, the WSI features and the
model checkpoint were provided to us by the authors of FG-TRACER and are not included
here. Without them the analysis scripts cannot be run, but the report and the figures
they produce are in this repository.

## Reproducing

With access to the data above and a GPU:

1. Clone [WSI-LLaVA](https://github.com/XinhengLyu/WSI-LLaVA).
2. Copy `LLaVA/llava/model/language_model/modeling_llava.py` from
   [FG-TRACER](https://github.com/AImageLab-zip/FG-TRACER) into
   `WSI_LLAVA/llava/model/language_model/`.
3. Copy the contents of `code/WSI-LLaVA/WSI_LLAVA/` over it, keeping the same folders.
4. Install the packages in `code/cluster_scripts/requirements_clean.txt`.
5. Use the scripts in `code/cluster_scripts/` as a guide. The paths inside them are those
   of our cluster and need to be changed.

The figures and the numbers quoted in the report are then produced by
`python scripts/make_all_figures.py`, run from `report/`, with the result JSONs in
`results/` and `brca_reports_min.json` and `brca_features_min.json` in `report/`.

## Authors

Giulia Moretti, Pierpaolo Stefano D'Acunzi and Lorenzo Rinaldi.

## Acknowledgements

Built on [WSI-LLaVA](https://github.com/XinhengLyu/WSI-LLaVA) (Liang et al., ICCV 2025)
and [FG-TRACER](https://github.com/AImageLab-zip/FG-TRACER). We thank the authors of
FG-TRACER for providing the data and the checkpoint used in this work.

## License

The files under `code/WSI-LLaVA/` are modified from WSI-LLaVA, released under the Apache
License 2.0 (see [code/WSI-LLaVA/LICENSE](code/WSI-LLaVA/LICENSE)), and adapt the
attention-blocking code of FG-TRACER.
