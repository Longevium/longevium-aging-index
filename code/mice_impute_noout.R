# LAI-Б v1.0 — шаг 4 протокола: множественная импутация MICE, m = 20.
# Модель импутации обучается ТОЛЬКО на обучающей части (аргумент ignore),
# но импутируются все строки. Проверочная часть не влияет на модель импутации.
suppressMessages({library(mice); library(arrow)})
set.seed(20261105)

d <- read.csv("for_mice.csv")
cat("строк:", nrow(d), " колонок:", ncol(d), "\n")

keys  <- d[, c("SEQN", "cycle", "split")]
ignore <- d$split == "test"

# ВАЛИДАЦИОННАЯ СХЕМА: исход в модель импутации НЕ входит
x <- d[, setdiff(names(d), c("SEQN", "split", "death_all", "na_cumhaz"))]
x$cycle        <- factor(x$cycle)
x$race         <- factor(x$race)
x$male         <- factor(x$male)
x$diabetes     <- factor(x$diabetes)
x$hypertension <- factor(x$hypertension)

meth <- make.method(x)
pred <- make.predictorMatrix(x)
cat("переменных с пропусками:", sum(colSums(is.na(x)) > 0), "\n")
cat("методы:", paste(unique(meth[meth != ""]), collapse = ", "), "\n")

t0 <- Sys.time()
imp <- mice(x, m = 20, maxit = 5, method = meth, predictorMatrix = pred,
            ignore = ignore, seed = 20261105, printFlag = TRUE)
cat("время импутации:", round(difftime(Sys.time(), t0, units = "mins"), 1), "мин\n")

saveRDS(imp, "mice_imp_noout.rds")

long <- complete(imp, action = "long", include = FALSE)
long$SEQN  <- rep(keys$SEQN, times = 20)
long$split <- rep(keys$split, times = 20)
long$cycle <- as.numeric(as.character(long$cycle))
for (v in c("male", "diabetes", "hypertension"))
  long[[v]] <- as.numeric(as.character(long[[v]]))
write_parquet(long, "mice_long_noout.parquet")
cat("сохранено:", nrow(long), "строк в mice_long_noout.parquet\n")
print(sessionInfo())
