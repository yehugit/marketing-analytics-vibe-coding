# Chapter 9: coverage. Truckloads per week relative to city population.
# Run from inside the ch09 folder:  Rscript ch09_coverage.R
suppressMessages(library(dplyr))
cities <- read.csv("data/cities.csv")
pop <- read.csv("data/cities_source.csv")[, c("city", "state", "pop2020")]
cov <- cities %>% left_join(pop, by = c("city", "state")) %>%
  mutate(per_million = truckloads / pop2020 * 1e6) %>%
  arrange(desc(truckloads))
cat("Largest by truckloads:\n"); print(head(cov[, c("city", "truckloads", "pop2020", "per_million")], 5), row.names = FALSE, digits = 3)
cat("Lowest per million residents:\n")
print(head(arrange(cov, per_million)[, c("city", "truckloads", "pop2020", "per_million")], 4), row.names = FALSE, digits = 3)
cat(sprintf("Overall: %.2f truckloads per million residents\n", sum(cov$truckloads) / sum(cov$pop2020) * 1e6))
