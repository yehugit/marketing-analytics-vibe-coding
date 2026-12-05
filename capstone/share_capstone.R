# Chapter 21: competitive response in a market share attraction model.
# Each brand's attraction = exp(base) * advertising^0.5 * price^-2;
# its share is its attraction divided by the sum over brands.
brands <- c("Larchmont", "Rival A", "Rival B")
base <- c(0, 0.1, -0.2)
adv <- c(209, 240, 150)      # weekly advertising, $ thousands
price <- c(12, 11.5, 10.5)
category <- 1700 / 0.30       # weekly category sales ($ thousands), Larchmont near 30 percent
share <- function(adv, price) { a <- exp(base) * adv^0.5 * price^-2; a / sum(a) }
margin <- 0.45
show <- function(label, adv) {
  s <- share(adv, price)
  profit <- margin * s[1] * category - adv[1]
  cat(sprintf("%-38s share %5.1f%%  sales %6.0f  profit after advertising %6.0f\n",
              label, 100 * s[1], s[1] * category, profit))
  invisible(profit)
}
p0 <- show("Today", adv)
p1 <- show("Larchmont +30%, rivals hold", adv * c(1.3, 1, 1))
p2 <- show("Larchmont +30%, Rival A matches", adv * c(1.3, 1.3, 1))
p3 <- show("Larchmont +30%, both rivals match", adv * c(1.3, 1.3, 1.3))
cat(sprintf("Profit change per week: rivals hold %+.0f; one matches %+.0f; both match %+.0f\n", p1 - p0, p2 - p0, p3 - p0))
