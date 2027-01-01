# TWINS

**A Foundation Model for Two-Sample Testing.** The interactive page of the paper: [twins-test.github.io](https://twins-test.github.io/) · [中文](https://twins-test.github.io/cn/)

![Two samples can look alike and still come from different distributions](preview.png)

Do two samples come from the same distribution? TWINS answers with a p-value, the kinds of change and the variables that changed. On the page you can play against it, see how it reads a survey experiment and a study of Alzheimer's disease, and test a table of your own.

The page is static. The model runs in the browser, and your data never leaves your computer. To run the page on your own machine, start `python3 -m http.server` in this folder and open `http://localhost:8000`.

| Folder | Content |
|---|---|
| `model/L` | The model, in ONNX format |
| `model/M` | A smaller version, used for large tables when the browser has no WebGPU |
| `examples` | The example tables. `income.csv` and `same.csv` hold households of the 2014 Annual Social and Economic Supplement of the Current Population Survey (US Census Bureau), `threeway.csv` is simulated |
| `cn` | The Chinese page |
| `vendor` | [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) 1.31.1 (MIT licence) |

Guojun Zhu, Chaoqi Wu, Mingshuo Liu, Zexi Cai and Doudou Zhou

[Paper](https://arxiv.org/abs/2612.50175)

```bibtex
@misc{zhu2026twins,
  title         = {A Foundation Model for Two-Sample Testing},
  author        = {Zhu, Guojun and Wu, Chaoqi and Liu, Mingshuo and Cai, Zexi and Zhou, Doudou},
  year          = {2026},
  eprint        = {2612.50175},
  archivePrefix = {arXiv},
  primaryClass  = {stat.ME}
}
```
