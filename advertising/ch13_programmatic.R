# Chapter 13: what a thousand impressions really cost once viewability and invalid traffic are counted
# Run from this folder. Inventory sources and rates are illustrative.
inv <- data.frame(
  source      = c("Open exchange", "Curated marketplace", "Private deal with a publisher"),
  price_cpm   = c(1.80, 3.20, 6.50),   # price per 1,000 impressions, $
  viewable    = c(0.45, 0.65, 0.80),   # share meeting the viewability standard
  invalid     = c(0.15, 0.05, 0.02),   # share of impressions from bots or other invalid traffic
  in_audience = c(0.30, 0.45, 0.60))   # share reaching the intended audience
inv$cost_viewable_human <- inv$price_cpm / (inv$viewable * (1 - inv$invalid))
inv$cost_effective      <- inv$cost_viewable_human / inv$in_audience
print(transform(inv, cost_viewable_human = round(cost_viewable_human, 2),
                cost_effective = round(cost_effective, 2)), row.names = FALSE)
