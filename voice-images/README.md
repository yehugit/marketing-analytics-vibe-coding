# Chapter 19: What Do Voices and Pictures Reveal? (voice-images)

This chapter is Python first; its translation section carries the measures into R.

The calls, photos and coder labels in data/ were simulated once, and the simulation scripts are not
part of these files. Run from this folder, in order (Python 3 with numpy, pandas, librosa, soundfile,
pillow, scikit-learn, statsmodels, matplotlib):

1. call_features.py   pitch, pauses, speaking rate (data/call_features.csv)
2. stress_score.py    the flawed and the revised stress scores (data/call_scores.csv)
3. photo_features.py  brightness and two background measures (data/photo_features.csv)
4. photo_analysis.py  coder check, photo score and price, pixel model with two splits
5. figures.py         Figures 19.2 and 19.5 (figures/fig19_2_pitch_hist_py.png, figures/fig19_5_photo_sheet_py.png; the older fig16_ files are superseded)
6. data_shapes.py     numbers behind Figures 19.1, 19.3 and 19.4
7. translate_r.R      R translation: magick brightness, base R WAV reader and autocorrelation pitch,
                      and the pitch-rise flags in Python and R against the truth (Table 19.1)

data/calls_truth.csv (call_id, stressed) is reader data: the true stress of each simulated caller.
The chapter's R section reads it for the Truth column and "classified correctly" row of Table 19.1.

python python/ch19_main.py, run from this folder, runs the chapter's main code block by block, in the order it appears in the
text, and rewrites data/call_features.csv and data/photo_features.csv (identical output); its
printed output is in python/ch19_main_output.txt. The pitch tracking takes about five minutes.

The random splits in the section on predicting from pixels are drawn in Python (random_state=16);
the R translation does not refit that model, so no split column is stored in the data.

Pretrained models (speech recognition, image embeddings) are not used in the worked examples; see the
book's setup page for downloading them. Plain ASCII in all scripts.
