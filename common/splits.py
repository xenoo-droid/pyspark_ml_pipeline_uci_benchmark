# Utilitas split stratified, subsample, fold CV, dan bobot kelas


# Tambahkan kolom strat_u seragam per kelas berbasis hash deterministik row_id
def add_stratified_u(df, label_col="label", id_col="row_id", seed=42, out_col="strat_u"):
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    order_w = Window.partitionBy(label_col).orderBy(F.xxhash64(F.col(id_col), F.lit(seed)), F.col(id_col))
    count_w = Window.partitionBy(label_col)
    return (
        df.withColumn("_rn_strat", F.row_number().over(order_w))
        .withColumn("_cnt_strat", F.count(F.lit(1)).over(count_w))
        .withColumn(out_col, (F.col("_rn_strat") - 1) / F.col("_cnt_strat"))
        .drop("_rn_strat", "_cnt_strat")
    )


# Bagi dataset menjadi train dan test stratified via sampleBy lalu simpan parquet
def split_train_test_sample_by(
    base_df,
    spark,
    train_path,
    test_path,
    label_col="label",
    id_col="row_id",
    train_frac=0.8,
    n_classes=7,
    seed=42,
):
    fractions = {c: train_frac for c in range(n_classes)}
    train_raw = base_df.stat.sampleBy(label_col, fractions=fractions, seed=seed)
    train_df = add_stratified_u(train_raw, label_col=label_col, id_col=id_col, seed=seed, out_col="strat_u")
    train_df.repartition(8).write.mode("overwrite").parquet(str(train_path))
    train = spark.read.parquet(str(train_path))
    test_df = base_df.join(train.select(id_col), on=id_col, how="left_anti")
    test_df.repartition(4).write.mode("overwrite").parquet(str(test_path))
    test = spark.read.parquet(str(test_path))
    return train, test


# Ambil subsample stratified dari train sekaligus isi kolom fold stratified
def subsample_with_folds(train_df, frac, k, u_col="strat_u", fold_col="fold"):
    from pyspark.sql import functions as F

    sub = train_df.filter(F.col(u_col) < frac)
    raw_fold = F.floor(F.col(u_col) / F.lit(float(frac)) * F.lit(k)).cast("int")
    return sub.withColumn(fold_col, F.least(raw_fold, F.lit(k - 1)))


# Tambahkan kolom bobot kelas berbanding terbalik terhadap frekuensi di train
def add_class_weights(train_df, label_col="label", weight_col="class_weight", n_classes=7):
    from itertools import chain
    from pyspark.sql import functions as F

    rows = train_df.groupBy(label_col).count().collect()
    counts = {int(r[label_col]): int(r["count"]) for r in rows}
    total = sum(counts.values())
    weights = {c: float(total) / (n_classes * counts[c]) for c in counts if counts[c] > 0}
    mapping = F.create_map([F.lit(x) for x in chain.from_iterable(weights.items())])
    return train_df.withColumn(weight_col, mapping[F.col(label_col)].cast("double"))
