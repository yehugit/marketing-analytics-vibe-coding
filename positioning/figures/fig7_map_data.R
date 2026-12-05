## Coordinates for the Chapter 7 map figures in the doc (plain ASCII).
## Superseded: the live charts now use figures/fig7_maps.csv written by python/ch07_main.py
## (Python signs). This R version writes figures/fig7_maps_r.csv so it cannot overwrite it.
## Sources the chapter's analysis scripts quietly and writes figures/fig7_maps_r.csv
suppressPackageStartupMessages({library(dplyr); library(MASS)})
quiet <- function(f) { e <- new.env(); invisible(capture.output(suppressWarnings(sys.source(f, envir = e)))); e }
a <- quiet("analysis_ch05.R")
s <- quiet("analysis_ch07_switching.R")
t <- quiet("analysis_ch07_text.R")
out <- rbind(
  data.frame(fig = "7.1", panel = "Unscaled ratings", kind = "brand", label = a$scores_raw$brand,
             x = a$scores_raw$PC1, y = a$scores_raw$PC2),
  data.frame(fig = "7.2", panel = "Standardized ratings", kind = "brand", label = a$m$brand,
             x = a$m$PC1, y = a$m$PC2),
  data.frame(fig = "7.2", panel = "Standardized ratings", kind = "attribute", label = a$cols9,
             x = a$pca$rotation[, 1] * 3, y = a$pca$rotation[, 2] * 3),
  data.frame(fig = "7.3", panel = "Raw switching counts", kind = "brand", label = s$brands,
             x = s$map_raw[, 1], y = s$map_raw[, 2]),
  data.frame(fig = "7.3", panel = "Switching relative to size", kind = "brand", label = s$brands,
             x = s$map_lift$points[, 1], y = s$map_lift$points[, 2]),
  data.frame(fig = "7.4", panel = "Raw word counts", kind = "brand", label = t$brands,
             x = t$Mraw[, 1], y = t$Mraw[, 2]),
  data.frame(fig = "7.4", panel = "tf-idf, normalized, centered", kind = "brand", label = t$brands,
             x = t$Mtf[, 1], y = t$Mtf[, 2]))
out$x <- round(out$x, 3); out$y <- round(out$y, 3)
write.csv(out, "figures/fig7_maps_r.csv", row.names = FALSE)
print(out)
cat("var explained unscaled PC1:", round(summary(a$pca_raw)$importance[2, 1], 3), "\n")
cat("var explained std PC1, PC2:", round(summary(a$pca)$importance[2, 1:2], 3), "\n")
