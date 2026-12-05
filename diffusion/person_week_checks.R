# Chapter 11: how the person-week file is built, and two silent ways to build it wrong.
# Run from inside the diffusion folder: Rscript person_week_checks.R
users <- read.csv("data/stridewell_users.csv")
edges <- read.csv("data/stridewell_friendships.csv")
n <- nrow(users); weeks <- 20

cat("users:", n, " friendship rows:", nrow(edges), "\n")
both <- sum(paste(edges$V1, edges$V2) %in% paste(edges$V2, edges$V1))
cat("pairs listed in both directions:", both, "\n")
cat("mean friends per user, counting each row once per person:",
    round(2 * nrow(edges) / n, 2), "\n")

build <- function(adopt_week, nbrs, same_week = FALSE) {
  rows <- vector("list", weeks)
  for (w in seq_len(weeks)) {
    at_risk <- which(is.na(adopt_week) | adopt_week >= w)
    fa <- vapply(at_risk, function(i) {
      f <- nbrs[[as.character(i)]]
      if (is.null(f)) return(FALSE)
      if (same_week) any(!is.na(adopt_week[f]) & adopt_week[f] <= w & f != i)
      else any(!is.na(adopt_week[f]) & adopt_week[f] < w)
    }, logical(1))
    rows[[w]] <- data.frame(user = at_risk, week = w, friend_adopted = fa,
                            adopted = !is.na(adopt_week[at_risk]) & adopt_week[at_risk] == w)
  }
  do.call(rbind, rows)
}
nb_both <- split(c(edges$V2, edges$V1), c(edges$V1, edges$V2))
nb_one  <- split(edges$V2, edges$V1)          # friendships read in one direction only
est <- function(pw) round(coef(summary(glm(adopted ~ friend_adopted, binomial, pw)))[2, 1:2], 3)

for (world in c("a", "b")) {
  aw <- users[[paste0("adopt_week_", world)]]
  pw <- build(aw, nb_both)
  cat("\nWorld", toupper(world), ": person-week rows", nrow(pw),
      " adopters", sum(pw$adopted), "\n")
  cat("  correct (both directions, earlier weeks):", est(pw), "\n")
  cat("  one direction only:                      ", est(build(aw, nb_one)), "\n")
  cat("  same-week adoptions counted as exposure: ", est(build(aw, nb_both, TRUE)), "\n")
}
# First rows of the person-week file for one user who adopted in world B
pw_b <- build(users$adopt_week_b, nb_both)
u <- pw_b$user[pw_b$adopted][1]
print(head(pw_b[pw_b$user == u, ], 12), row.names = FALSE)

# A user who adopted in week 5 or later after a friend adopted (world B), for the chapter's example
aw <- users$adopt_week_b
cand <- unique(pw_b$user[pw_b$adopted & pw_b$friend_adopted & pw_b$week >= 5 & pw_b$week <= 7])
u <- cand[1]
cat("\nExample user", u, "adopted in week", aw[u], "\n")
print(edges[edges$V1 == u | edges$V2 == u, ], row.names = FALSE)
f <- nb_both[[as.character(u)]]
print(data.frame(friend = f, adopt_week_b = aw[f]), row.names = FALSE)
print(pw_b[pw_b$user == u, ], row.names = FALSE)

# Share of person-weeks marked as exposed to an adopting friend, world B
pw_one <- build(users$adopt_week_b, nb_one)
cat("\nWorld B share of person-weeks exposed: both directions",
    round(mean(pw_b$friend_adopted), 3), " one direction", round(mean(pw_one$friend_adopted), 3), "\n")
cat("mean friends found per user, one direction:",
    round(mean(sapply(as.character(1:n), function(i) length(nb_one[[i]]))), 2), "\n")
