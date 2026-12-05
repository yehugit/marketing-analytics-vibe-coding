# Chapter 7: present value, the two timing conventions, and the value of
# winning a rival's members. Run from inside the ch07 folder.

# ---- present value of a stream, both conventions ----
pv_end   <- function(cf, i) sum(cf / (1 + i)^(seq_along(cf)))       # end of year
pv_start <- function(cf, i) sum(cf / (1 + i)^(seq_along(cf) - 1))   # start of year
cf <- c(100, 100, 100)
cat(sprintf("Three payments of $100 at 10%%: end-of-year %.2f, start-of-year %.2f\n",
            pv_end(cf, 0.10), pv_start(cf, 0.10)))

# closed form for a constant margin, start-of-year receipts
clv_closed <- function(m, r, i) m * (1 + i) / (1 + i - r)
cat(sprintf("Closed form, m = 100, r = 0.80, i = 0.10: %.2f\n", clv_closed(100, 0.80, 0.10)))

# ---- winning a rival's members ----
leave <- 0.30; join <- 0.15; m <- 70; i <- 0.10; years <- 20; n <- 1000
project <- function(N1, M1) {
  N <- numeric(years); M <- numeric(years); N[1] <- N1; M[1] <- M1
  for (t in 2:years) {
    N[t] <- (1 - leave) * N[t - 1] + join * M[t - 1]
    M[t] <- leave * N[t - 1] + (1 - join) * M[t - 1]
  }
  N
}
N_pay  <- project(n, 0)
N_none <- project(join * n, (1 - join) * n)
gain_before_incentive <- pv_start(m * N_pay, i) - pv_start(m * N_none, i)
break_even <- gain_before_incentive / n
cat(sprintf("Members with Wrenfield, years 1-3 if it pays:   %s\n",
            paste(round(N_pay[1:3], 1), collapse = ", ")))
cat(sprintf("Members with Wrenfield, years 1-3 if it doesn't: %s\n",
            paste(round(N_none[1:3], 1), collapse = ", ")))
cat(sprintf("Long-run members either way: %.1f\n", n * join / (leave + join)))
cat(sprintf("Value of the group if it pays (before incentive): $%.2f\n", pv_start(m * N_pay, i)))
cat(sprintf("Value if it does not pay: $%.2f\n", pv_start(m * N_none, i)))
cat(sprintf("Break-even incentive per targeted member: $%.2f\n", break_even))
cat(sprintf("Value per switcher, ignoring what happens without the offer: $%.2f\n",
            pv_start(m * N_pay, i) / n))
# check with root finding
f <- function(inc) (pv_start(m * N_pay, i) - inc * n) - pv_start(m * N_none, i)
cat(sprintf("uniroot check: $%.2f\n", uniroot(f, c(0, 1000))$root))
