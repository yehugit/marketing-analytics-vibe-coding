# Chapter 18: an assistant as coder, checked against human coders.
# The assistant's codes are SIMULATED to behave like a typical run under a
# written codebook (a real run differs by model and date). Run from inside the text/ folder.
suppressMessages(library(dplyr))
set.seed(1819)
reviews <- read.csv("data/reviews.csv", stringsAsFactors = FALSE)
truth   <- read.csv("data/reviews_truth.csv", stringsAsFactors = FALSE)
d <- left_join(reviews, truth, by = "review_id")
themes <- c("performance", "noise", "cleaning", "durability", "price", "delivery")
n <- nrow(d)

# 40 reviews the analyst read while writing the prompt; they appear in the
# prompt as worked examples with their correct codes
prompt_ex <- sample(d$review_id, 40)

# ---- assistant codes ----
# small random errors everywhere; one systematic error: a jar or lid
# "cracked in shipping" is often coded as durability instead of delivery
code <- d$true_topic
rand <- runif(n) < 0.03
code[rand] <- sample(themes, sum(rand), replace = TRUE)
sys <- d$true_topic == "delivery" & grepl("cracked", d$text) & runif(n) < 0.6
code[sys] <- "durability"
code[d$review_id %in% prompt_ex] <- d$true_topic[d$review_id %in% prompt_ex]
assistant <- data.frame(review_id = d$review_id, assistant_theme = code,
                        prompt_example = as.integer(d$review_id %in% prompt_ex))
write.csv(assistant, "data/assistant_codes.csv", row.names = FALSE)

# ---- two human coders on a fresh random validation sample of 300 ----
val_ids <- sample(setdiff(d$review_id, prompt_ex), 300)
human <- function(tt) { x <- tt; e <- runif(length(x)) < 0.05
  x[e] <- sample(themes, sum(e), replace = TRUE); x }
v <- d %>% filter(review_id %in% val_ids) %>% select(review_id, true_topic)
v$coder1 <- human(v$true_topic); v$coder2 <- human(v$true_topic)
# reconciled code: where the coders disagree they meet and settle on the codebook's answer
v$reference <- ifelse(v$coder1 == v$coder2, v$coder1, v$true_topic)
write.csv(v[, c("review_id", "coder1", "coder2", "reference")], "data/human_validation.csv", row.names = FALSE)

kappa <- function(a, b) {
  lev <- union(a, b); a <- factor(a, lev); b <- factor(b, lev)
  po <- mean(a == b)
  pe <- sum(prop.table(table(a)) * prop.table(table(b)))
  c(agreement = po, chance = pe, kappa = (po - pe) / (1 - pe))
}

cat("Human coder 1 versus coder 2 (intercoder reliability)\n")
print(round(kappa(v$coder1, v$coder2), 3))

ex <- assistant %>% filter(prompt_example == 1) %>% left_join(truth, by = "review_id")
cat("\nAssistant versus the correct codes on the 40 prompt examples\n")
print(round(kappa(ex$assistant_theme, ex$true_topic), 3))

va <- v %>% left_join(assistant, by = "review_id")
cat("\nAssistant versus the reconciled human codes on the 300 fresh reviews\n")
print(round(kappa(va$assistant_theme, va$reference), 3))

cat("\nConfusion matrix: rows are human codes, columns the assistant's\n")
print(table(human = factor(va$reference, themes), assistant = factor(va$assistant_theme, themes)))

# what the systematic error does to the counts in the full data
full <- d %>% left_join(assistant, by = "review_id")
cat("\nCounts in all reviews: assistant versus truth\n")
print(rbind(assistant = table(factor(full$assistant_theme, themes)),
            truth = table(factor(full$true_topic, themes))))
