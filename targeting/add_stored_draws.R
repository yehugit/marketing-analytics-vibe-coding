# add_stored_draws.R -- store the chapter's random draws as columns in the data,
# so that R and Python use the same rows. Run once from this folder after
# ch06_simulate.R. Plain ASCII.
#   test_mailing.csv gains `half` ("build" or "eval"): the split of customers into
#     a model-building half and an evaluation half, drawn within the mailed and the
#     held-out groups exactly as targeting_models.R draws it (set.seed(808)).
#   customers.csv gains `resort_a` and `resort_b`: each customer's row position in
#     two randomly re-sorted copies of the customer table, drawn exactly as
#     ch06_rfm.R draws them (set.seed(1), then two calls to sample()). They are
#     used only to show that quintile scores with ties depend on row order.
suppressPackageStartupMessages(library(dplyr))
orders  <- read.csv("data/orders.csv", stringsAsFactors = FALSE)
mailing <- read.csv("data/test_mailing.csv", stringsAsFactors = FALSE)
customers <- read.csv("data/customers.csv", stringsAsFactors = FALSE)
mailing   <- mailing[, c("customer_id", "mailed", "ordered")]
customers <- customers[, setdiff(names(customers), c("resort_a", "resort_b"))]

# split, as in targeting_models.R (feat is in customer_id order there)
ids <- sort(unique(orders$customer_id))
feat <- data.frame(customer_id = ids, stringsAsFactors = FALSE) %>%
  inner_join(mailing, by = "customer_id")
set.seed(808)
feat <- feat %>% group_by(mailed) %>%
  mutate(half = ifelse(sample(n()) <= n() / 2, "build", "eval")) %>% ungroup()
mailing <- mailing %>% left_join(feat %>% select(customer_id, half), by = "customer_id")
if (file.exists("data/split.csv")) {
  old <- read.csv("data/split.csv", stringsAsFactors = FALSE)
  chk <- merge(old, mailing, by = "customer_id")
  stopifnot(nrow(chk) == nrow(mailing), all(chk$half.x == chk$half.y))
}
write.csv(mailing, "data/test_mailing.csv", row.names = FALSE)

# re-sorted row orders, as in ch06_rfm.R (cust is in customer_id order there)
set.seed(1)
p1 <- sample(length(ids)); p2 <- sample(length(ids))
pos1 <- integer(length(ids)); pos1[p1] <- seq_along(p1)
pos2 <- integer(length(ids)); pos2[p2] <- seq_along(p2)
customers <- customers %>%
  left_join(data.frame(customer_id = ids, resort_a = pos1, resort_b = pos2,
                       stringsAsFactors = FALSE), by = "customer_id")
write.csv(customers, "data/customers.csv", row.names = FALSE)
cat("half:\n"); print(table(mailing$half, mailing$mailed))
