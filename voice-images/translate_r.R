# translate_r.R
# The chapter's two measurements, translated from Python to R.
# Images: brightness with the magick package. Audio: a hand-written WAV reader and
# an autocorrelation pitch tracker in base R. Run from the chapter folder
# (Rscript translate_r.R); the true stress of each call is read from data/calls_truth.csv.
# Plain ASCII only.

suppressPackageStartupMessages({ library(magick); library(png) })
pf <- read.csv(file.path("data", "photo_features.csv"))

# ---- Images ----------------------------------------------------------
bright_magick <- sapply(pf$photo_id, function(f) {
  img <- image_read(file.path("data", "photos", f))
  g <- image_convert(img, colorspace = "gray")
  mean(as.integer(image_data(g, channels = "gray")))
})
bright_601 <- sapply(pf$photo_id, function(f) {
  a <- readPNG(file.path("data", "photos", f)) * 255
  mean(0.299 * a[, , 1] + 0.587 * a[, , 2] + 0.114 * a[, , 3])
})
cat(sprintf("Brightness, Python (PIL):          mean %.2f\n", mean(pf$brightness)))
cat(sprintf("Brightness, R magick gray:         mean %.2f, mean abs gap %.2f, max gap %.2f\n",
            mean(bright_magick), mean(abs(bright_magick - pf$brightness)), max(abs(bright_magick - pf$brightness))))
cat(sprintf("Brightness, R with PIL's weights:  mean %.2f, mean abs gap %.2f\n",
            mean(bright_601), mean(abs(bright_601 - pf$brightness))))
cat(sprintf("Correlation, magick vs PIL: %.4f\n", cor(bright_magick, pf$brightness)))
write.csv(data.frame(photo_id = pf$photo_id, r_bright = bright_magick),
          file.path("data", "r_brightness.csv"), row.names = FALSE)

# ---- Audio -----------------------------------------------------------
read_wav16 <- function(path) {
  con <- file(path, "rb"); on.exit(close(con))
  readBin(con, "raw", 12)                                  # RIFF header
  sr <- NA
  repeat {
    id <- rawToChar(readBin(con, "raw", 4))
    size <- readBin(con, "integer", 1, size = 4, endian = "little")
    if (id == "fmt ") {
      fmt <- readBin(con, "raw", size)
      sr <- readBin(fmt[5:8], "integer", 1, size = 4, endian = "little")
    } else if (id == "data") {
      x <- readBin(con, "integer", size / 2, size = 2, endian = "little")
      return(list(y = x / 32768, sr = sr))
    } else readBin(con, "raw", size)
  }
}

frames_db <- function(y, n = 2048, hop = 512) {
  starts <- seq(1, length(y) - n + 1, by = hop)
  rms <- sapply(starts, function(s) sqrt(mean(y[s:(s + n - 1)]^2)))
  list(db = 20 * log10(rms / max(rms) + 1e-10), starts = starts)
}

f0_acf <- function(seg, sr, n = 1024, hop = 512) {
  lag_lo <- floor(sr / 400); lag_hi <- ceiling(sr / 60)
  starts <- seq(1, length(seg) - n + 1, by = hop)
  f0 <- sapply(starts, function(s) {
    x <- seg[s:(s + n - 1)]; x <- x - mean(x)
    if (sum(x^2) < 1e-4) return(NA)
    ac <- acf(x, lag.max = lag_hi, plot = FALSE)$acf[-1]
    lag <- which.max(ac[lag_lo:lag_hi]) + lag_lo - 1
    if (ac[lag] < 0.6) NA else sr / lag
  })
  median(f0, na.rm = TRUE)
}

calls <- read.csv(file.path("data", "call_features.csv"))
res <- t(sapply(calls$file, function(f) {
  w <- read_wav16(file.path("data", "calls", f)); y <- w$y; sr <- w$sr
  fr <- frames_db(y); loud <- fr$db > -35
  r <- rle(loud); ends <- cumsum(r$lengths); begins <- ends - r$lengths + 1
  quiet <- which(!r$values & begins > 1 & ends < length(loud))
  gap_sec <- r$lengths[quiet] * 512 / sr
  first <- quiet[which(gap_sec > 0.6)[1]]
  cut1 <- fr$starts[begins[first]]; cut2 <- fr$starts[ends[first]]
  c(f0_greeting = f0_acf(y[1:cut1], sr), f0_complaint = f0_acf(y[cut2:length(y)], sr))
}))
calls$r_f0_g <- res[, 1]; calls$r_f0_c <- res[, 2]
calls$r_rise <- 12 * log2(calls$r_f0_c / calls$r_f0_g)
cat(sprintf("\nComplaint pitch, Python pyin median %.1f Hz; R autocorrelation median %.1f Hz\n",
            median(calls$f0_complaint_hz), median(calls$r_f0_c)))
cat(sprintf("Mean abs gap in complaint pitch: %.1f Hz; calls off by more than 20 percent: %d\n",
            mean(abs(calls$r_f0_c - calls$f0_complaint_hz)),
            sum(abs(calls$r_f0_c / calls$f0_complaint_hz - 1) > 0.2)))
cat(sprintf("Correlation of pitch rise, R vs Python: %.3f\n", cor(calls$r_rise, calls$pitch_rise_semitones)))
write.csv(calls[, c("call_id", "r_f0_g", "r_f0_c", "r_rise")], file.path("data", "r_pitch.csv"), row.names = FALSE)

# ---- Flags: pitch rise above -0.5 semitones, Python and R, against the truth ----
truth <- read.csv(file.path("data", "calls_truth.csv"))
cmp <- merge(calls, truth[, c("call_id", "stressed")], by = "call_id")
cmp$flag_py <- as.integer(cmp$pitch_rise_semitones > -0.5)
cmp$flag_r  <- as.integer(cmp$r_rise > -0.5)
for (v in c("flag_py", "flag_r", "stressed")) {
  cat(sprintf("%-8s flagged %3d, correct %3d, cancellation flagged %.3f / not flagged %.3f\n", v,
              sum(cmp[[v]]), sum(cmp[[v]] == cmp$stressed),
              mean(cmp$churned_90d[cmp[[v]] == 1]), mean(cmp$churned_90d[cmp[[v]] == 0])))
}
dis <- cmp[cmp$flag_py != cmp$flag_r, ]
cat(sprintf("Flags differ on %d calls: %d calm; R complaint pitch higher in %d\n", nrow(dis),
            sum(dis$stressed == 0), sum(dis$r_f0_c > dis$f0_complaint_hz)))
