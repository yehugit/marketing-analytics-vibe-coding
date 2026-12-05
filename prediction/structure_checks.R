# structure_checks.R
# The layout of members.csv: a few rows, and how the category counts pile up at zero.
# Run from inside the prediction folder.
members <- read.csv("data/members.csv")
cat("Rows:", nrow(members), " columns:", ncol(members), "\n")
print(members[members$member_id %in% c("M00001", "M00003", "M00085"),
              c("member_id", "age", "trips", "lotion_unscented", "supplements", "baby_next90")],
      row.names = FALSE)
cat("\nUnscented lotion, bottles bought in six months:\n")
print(table(members$lotion_unscented))
cat(sprintf("Share of members with none: %.1f%%\n", 100 * mean(members$lotion_unscented == 0)))
