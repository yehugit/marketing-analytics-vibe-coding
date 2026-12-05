# Chapter 9 figures. Run after ch09_location.R, ch09_routing.R, ch09_calls.R.
suppressMessages(library(ggplot2))
cities <- read.csv("data/cities.csv")
L <- readRDS("data/location_results.rds"); R <- readRDS("data/routing_results.rds"); C <- readRDS("data/calls_results.rds")
dir.create("figures", showWarnings = FALSE)
sites <- data.frame(
  label = c("Center of gravity", "Best single site", "Flat-earth site", "Two sites", "Two sites"),
  lat = c(L$cog[1], L$one$par[1], L$one_f$par[1], L$two[1, 1], L$two[1, 3]),
  lon = c(L$cog[2], L$one$par[2], L$one_f$par[2], L$two[1, 2], L$two[1, 4]))
p1 <- ggplot(cities, aes(lon, lat)) +
  geom_point(aes(size = truckloads), shape = 21, fill = "grey80") +
  geom_point(data = sites, aes(shape = label), size = 3.5) +
  scale_shape_manual(values = c(4, 17, 15, 8)) +
  coord_quickmap() + theme_bw(base_size = 11) +
  labs(x = "Longitude", y = "Latitude", size = "Truckloads per week", shape = NULL)
ggsave("figures/fig9_1_sites.png", p1, width = 7.5, height = 4.5, dpi = 300)

rt <- R$rt
path <- function(t, nm) data.frame(rt[c(t, t[1]), ], tour = nm, step = seq_along(c(t, t[1])))
tours <- rbind(path(R$nn, "Nearest neighbor (2,966 miles)"), path(R$ex$tour, "Shortest tour (2,668 miles)"))
p2 <- ggplot(tours, aes(lon, lat)) + geom_path() + geom_point(data = rt, size = 2) +
  geom_text(data = rt, aes(label = city), size = 2.6, vjust = -0.8) +
  facet_wrap(~tour) + coord_quickmap() + theme_bw(base_size = 11) + labs(x = "Longitude", y = "Latitude")
ggsave("figures/fig9_2_tours.png", p2, width = 8, height = 4, dpi = 300)

pick <- c("Harbor Grill Group", "Tallow and Rye", "Bayside Catering")
cur <- do.call(rbind, lapply(pick, function(a) rbind(
  data.frame(account = a, calls = 0:10, margin = C$tru[, a], curve = "True"),
  data.frame(account = a, calls = 0:10, margin = C$pred[, a], curve = "Estimated"))))
p3 <- ggplot(cur, aes(calls, margin, linetype = curve)) + geom_line() + geom_point(size = 1.2) +
  facet_wrap(~account, scales = "free_y") + theme_bw(base_size = 11) +
  labs(x = "Calls per month", y = "Monthly gross margin (dollars)", linetype = NULL)
ggsave("figures/fig9_3_response.png", p3, width = 8, height = 3.2, dpi = 300)
cat("figures written\n")
