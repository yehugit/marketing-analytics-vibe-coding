# Marketing Analytics with Vibe Coding

Companion repository for *Marketing Analytics with Vibe Coding: Getting the Right Answer from AI in Python*.

Companion site: exercises and a question finder, at the GitHub Pages address for this repository (the source is in `docs/`).

## Chapter folders

Each chapter has one folder with its data (`data/`), the Python scripts that produce every result printed in the chapter (`python/`), its figures (`figures/`), and a README that lists the files. Download a chapter's folder, open it in Visual Studio Code, and run the scripts from inside it, so that paths such as `data/tallgrass_sales.csv` work as printed. For example, from the `trust` folder:

```
python python/ch01_main.py
```

Install the packages once with `pip install -r requirements.txt` from the top of this repository (the book was tested with Python 3.13).

Your output should match the book's. Where an analysis rests on random draws, such as a bootstrap, a random forest, or a Bayesian sampler, a newer package version or a different computer can change the last digit or two even with the same seed.

| Chapter | Folder |
|---|---|
| Chapter 1. Analytics with AI Assistants: Can You Trust the Answer? | [trust/](trust/) |
| Chapter 2. Marketing Data and Data Preparation: What Do the Data Actually Say? | [data/](data/) |
| Chapter 3. Consumer Choice Models: How Do Customers Choose? | [choice/](choice/) |
| Chapter 4. Regression and Market Response: What Drives Sales? | [regression/](regression/) |
| Chapter 5. Prediction and Machine Learning: What Will Happen Next? | [prediction/](prediction/) |
| Chapter 6. Segmentation: Who Are Our Customers? | [segmentation/](segmentation/) |
| Chapter 7. Positioning and Perceptual Maps: How Do Customers See Us? | [positioning/](positioning/) |
| Chapter 8. Targeting and Personalization: Whom Should We Target? | [targeting/](targeting/) |
| Chapter 9. Customer Lifetime Value: What Is a Customer Worth? | [customer-value/](customer-value/) |
| Chapter 10. Product Design and Conjoint Analysis: What Should We Build? | [product-design/](product-design/) |
| Chapter 11. New Product Diffusion: How Will It Spread? | [diffusion/](diffusion/) |
| Chapter 12. Pricing: What Should We Charge? | [pricing/](pricing/) |
| Chapter 13. Advertising and Attribution: Is the Advertising Working? | [advertising/](advertising/) |
| Chapter 14. Sales Promotions: Do Promotions Pay? | [promotions/](promotions/) |
| Chapter 15. Distribution and Sales Force: Where and How Should We Sell? | [distribution/](distribution/) |
| Chapter 16. Experiments and A/B Testing: Did It Work? | [experiments/](experiments/) |
| Chapter 17. Causal Inference from Observational Data: What Caused That? | [causal/](causal/) |
| Chapter 18. Text Analytics: What Are Customers Saying? | [text/](text/) |
| Chapter 19. Voice and Image Analytics: What Do Voices and Pictures Reveal? | [voice-images/](voice-images/) |
| Chapter 20. Synthetic Respondents: Can AI Stand In for Customers? | [ai-customers/](ai-customers/) |
| Chapter 21. Marketing Mix Modeling: Putting It All Together | [capstone/](capstone/) |

## Other material

- [online-sections/](online-sections/): sections that appear online rather than in print, with their prompts, code, and output.
- [watch-for/](watch-for/): the full versions of the book's Watch For notes, with code and output.
- [exercises/](exercises/): end-of-chapter exercises, one file per chapter.
- [r-bonus/](r-bonus/): the R translation of each chapter's analysis. The chapter folders also hold the R scripts (`.R` files).
- [finder/](finder/) and [tools/](tools/): sources and build scripts for the companion site.
