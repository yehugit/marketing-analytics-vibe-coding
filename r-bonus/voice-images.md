# Chapter 19. Voice and Image Analytics: What Do Voices and Pictures Reveal?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

In this chapter the translation runs from Python to R. R can do the same work in two ways. The reticulate package runs Python libraries from inside R, so an R user can call librosa directly and get identical numbers; that is the simplest route when Python is installed. The other route uses R's own tools, and it is the one that tests whether the measures depend on the language.

> **Prompt**
>
> Translate the brightness measure and the pitch measures into R without calling Python. For the calls, read the WAV files and estimate pitch in base R. Then flag a call as stressed if its pitch rises more than -0.5 semitones from the greeting to the complaint, and compare the R results with the Python results.

The assistant's R brightness measure converts each photo to gray and averages it. For pitch, R has no installed equivalent of pYIN in this setup, so the assistant wrote a short WAV reader and a pitch tracker based on autocorrelation: within each 46-millisecond frame it finds the delay at which the signal best matches itself and converts that delay to a frequency. The code reads the Python results saved earlier, so it can print the two side by side:

```r
suppressPackageStartupMessages({ library(magick); library(png) })
pf <- read.csv("data/photo_features.csv")         # Python's measures, saved earlier
calls <- read.csv("data/call_features.csv")

# Brightness: magick's gray conversion, then the same average with Pillow's weights
br <- sapply(pf$photo_id, function(f) {
  g <- image_convert(image_read(file.path("data/photos", f)), colorspace = "gray")
  mean(as.integer(image_data(g, channels = "gray")))
})
br601 <- sapply(pf$photo_id, function(f) {
  a <- readPNG(file.path("data/photos", f)) * 255
  mean(0.299 * a[, , 1] + 0.587 * a[, , 2] + 0.114 * a[, , 3])
})
cat(sprintf("Brightness: Python mean %.2f; R mean %.2f, mean gap %.2f, largest gap %.2f\n",
  mean(pf$brightness), mean(br), mean(abs(br - pf$brightness)), max(abs(br - pf$brightness))))
cat(sprintf("R with Pillow's weights: mean gap %.2f\n", mean(abs(br601 - pf$brightness))))

# Pitch: read the 16-bit samples, find the first long silence, track pitch by autocorrelation
read_wav16 <- function(path) {
  con <- file(path, "rb"); on.exit(close(con)); readBin(con, "raw", 12)
  repeat {
    id <- rawToChar(readBin(con, "raw", 4))
    size <- readBin(con, "integer", 1, size = 4, endian = "little")
    if (id == "fmt ") sr <- readBin(readBin(con, "raw", size)[5:8], "integer", 1, size = 4, endian = "little")
    else if (id == "data") return(list(y = readBin(con, "integer", size / 2, size = 2, endian = "little") / 32768, sr = sr))
    else readBin(con, "raw", size)
  }
}
f0_acf <- function(seg, sr, n = 1024, hop = 512) {   # median pitch over 46-millisecond frames
  lo <- floor(sr / 400); hi <- ceiling(sr / 60)
  f0 <- sapply(seq(1, length(seg) - n + 1, by = hop), function(s) {
    x <- seg[s:(s + n - 1)]; x <- x - mean(x)
    if (sum(x^2) < 1e-4) return(NA)
    ac <- acf(x, lag.max = hi, plot = FALSE)$acf[-1]
    lag <- which.max(ac[lo:hi]) + lo - 1
    if (ac[lag] < 0.6) NA else sr / lag
  })
  median(f0, na.rm = TRUE)
}
pitch <- t(sapply(calls$file, function(f) {
  w <- read_wav16(file.path("data/calls", f)); y <- w$y; sr <- w$sr
  st <- seq(1, length(y) - 2047, by = 512)
  rms <- sapply(st, function(s) sqrt(mean(y[s:(s + 2047)]^2)))
  r <- rle(20 * log10(rms / max(rms) + 1e-10) > -35)  # runs of sound and silence
  ends <- cumsum(r$lengths); begins <- ends - r$lengths + 1
  quiet <- which(!r$values & begins > 1 & ends < length(st))
  first <- quiet[which(r$lengths[quiet] * 512 / sr > 0.6)[1]]
  c(f0_acf(y[1:st[begins[first]]], sr), f0_acf(y[st[ends[first]]:length(y)], sr))
}))
calls$r_rise <- 12 * log2(pitch[, 2] / pitch[, 1])
cat(sprintf("Complaint pitch: Python median %.1f Hz; R median %.1f Hz; calls off by more than 20 percent: %d\n",
  median(calls$f0_complaint_hz), median(pitch[, 2]), sum(abs(pitch[, 2] / calls$f0_complaint_hz - 1) > 0.2)))
cat(sprintf("Correlation of pitch rise, R with Python: %.3f\n", cor(calls$r_rise, calls$pitch_rise_semitones)))

# Flags: pitch rise above -0.5 semitones
for (v in c("Python", "R")) {
  flag <- if (v == "Python") calls$pitch_rise_semitones > -0.5 else calls$r_rise > -0.5
  cat(sprintf("%-6s flagged %d; 90-day cancellation %.1f%% flagged / %.1f%% not flagged\n", v, sum(flag),
    100 * mean(calls$churned_90d[flag]), 100 * mean(calls$churned_90d[!flag])))
}
dif <- (calls$pitch_rise_semitones > -0.5) != (calls$r_rise > -0.5)
cat(sprintf("Flags differ on %d calls; R complaint pitch higher in %d of them\n",
  sum(dif), sum(pitch[dif, 2] > calls$f0_complaint_hz[dif])))
```

Running it prints:

```text
Brightness: Python mean 162.40; R mean 162.34, mean gap 1.80, largest gap 7.79
R with Pillow's weights: mean gap 0.13
Complaint pitch: Python median 119.3 Hz; R median 121.5 Hz; calls off by more than 20 percent: 0
Correlation of pitch rise, R with Python: 0.951
Python flagged 104; 90-day cancellation 41.3% flagged / 8.8% not flagged
R      flagged 111; 90-day cancellation 38.7% flagged / 9.3% not flagged
Flags differ on 7 calls; R complaint pitch higher in 7 of them
```

Because the calls are simulated, the file calls_truth.csv records whether each caller was truly stressed, and a few more lines score both sets of flags against it:

```r
truth <- merge(calls, read.csv("data/calls_truth.csv"), by = "call_id")   # true stress: known only because the calls are simulated
for (v in c("Python", "R", "Truth")) {
  flag <- switch(v, Python = truth$pitch_rise_semitones > -0.5, R = truth$r_rise > -0.5, Truth = truth$stressed == 1)
  cat(sprintf("%-6s flagged %d; classified correctly %d; 90-day cancellation %.1f%% flagged / %.1f%% not flagged\n",
    v, sum(flag), sum(flag == (truth$stressed == 1)), 100 * mean(truth$churned_90d[flag]), 100 * mean(truth$churned_90d[!flag])))
}
```

Running it prints:

```text
Python flagged 104; classified correctly 240; 90-day cancellation 41.3% flagged / 8.8% not flagged
R      flagged 111; classified correctly 233; 90-day cancellation 38.7% flagged / 9.3% not flagged
Truth  flagged 104; classified correctly 240; 90-day cancellation 41.3% flagged / 8.8% not flagged
```

Table 19.1. The chapter's measures in Python and in R

| Measure | Python | R | Truth |
|---|---|---|---|
| Mean photo brightness, 0 to 255 | 162.40 | 162.34 | not defined |
| Largest gap for a single photo |  | 7.79 |  |
| Median complaint pitch, hertz | 119.3 | 121.5 | not recorded in hertz |
| Correlation of pitch rise, R with Python |  | 0.951 |  |
| Calls flagged as stressed (pitch rise above -0.5 semitones) | 104 | 111 | 104 stressed |
| Calls classified correctly | 240 | 233 |  |
| 90-day cancellation, flagged / not flagged | 41.3% / 8.8% | 38.7% / 9.3% | 41.3% / 8.8% |

The brightness averages nearly match, yet single photos differ by as much as 7.79 points on a scale of 255. The cause is a default. Python's Pillow library converts color to gray with the weights 0.299 for red, 0.587 for green, and 0.114 for blue, a standard from television in the 1980s. The magick package's default gray conversion uses the weights 0.2126, 0.7152, and 0.0722, the newer standard for high-definition video. The two agree on white, black, and gray pixels and disagree on vivid colors, which is why the largest gaps fall on the most vivid photos. Computing brightness in R with Pillow's weights shrinks the average gap from 1.80 to 0.13, the remainder coming from Pillow's rounding of each pixel to a whole number. Neither weighting is wrong. A study that reports "brightness" should say which one it used, because the choice moves results that compare colorful and muted images.

The pitch measures agree closely on most calls: the median complaint pitch differs by 2.2 hertz, and no call is off by more than 20 percent, so neither tracker made an octave error. The flags differ on seven calls. All seven are calm men whose voices fall low at the ends of their phrases, and in each the R tracker reported a higher complaint pitch than pYIN did. The simple autocorrelation tracker discards frames where the match is weak, which happens most often in the quiet, falling ends of phrases, so it averages over the higher parts of the voice and understates the fall. Those seven calm callers crossed the threshold and were flagged.

Neither tracker is the true pitch; both are estimates built on different rules about which moments of sound to count. The comparison table shows what each set of rules does to a business conclusion. The R version would have sent retention offers to seven calm customers, and the flagged group's cancellation rate would have looked lower than it is. Small differences in measurement become differences in who gets a phone call. The check that caught them is the one used throughout this book: run the analysis two ways and explain every difference before trusting either.
