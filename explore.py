# %%
import polars as pl
from datasets import load_dataset
from bisect import bisect_left, bisect_right
from datetime import timedelta

import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# %%
df_meta = load_dataset("McAuley-Lab/Amazon-Reviews-2023", 
                       "raw_meta_Electronics", 
                       split="full")

# %%
df_reviews = load_dataset("McAuley-Lab/Amazon-Reviews-2023", 
                       "raw_review_Electronics", 
                       split="full")

# %%
keys = df_reviews.select_columns(["parent_asin"]).to_polars()

# %%
counts = (
    keys.group_by("parent_asin")
        .agg(pl.len().alias("n_reviews"))
        .filter(pl.col("n_reviews") >= 50)
        .sort("n_reviews", descending=True)
)



# %%
meta = pl.from_arrow(df_meta.data.table) 

# %%
print(meta.columns)

# %%
with pl.Config(tbl_cols=-1):
    print(meta.head())

# %%
print(meta.shape)

# %%
with pl.Config(tbl_cols=-1):
    print(meta.describe())

# %%
meta = meta.unique().drop_nulls(subset=["main_category", "parent_asin"]) #.filter(pl.col("price").is_not_null())
meta = meta.drop([column for column in ("features", "description", "images", "videos", "details", "bought_together", "subtitle", "author") if column in meta.columns])
meta = meta.filter(pl.col("main_category") == 'Camera & Photo')
print(meta.shape)
# %%
meta = meta.filter(pl.col("parent_asin").is_in(keys['parent_asin'].to_list()))

# %%
asins = set(meta["parent_asin"].to_list())
filtered_reviews = df_reviews.filter(
    lambda review: review["parent_asin"] in asins
)
batches = (
    pl.from_dicts(batch)
    for batch in filtered_reviews.iter(batch_size=10_000)
)
revs = pl.concat(
    (pl.from_dicts(batch) for batch in filtered_reviews.iter(batch_size=10_000)),
    how="vertical",
)
# %%
revs = revs.unique()
revs = revs.drop("images", strict=False)
print(revs.shape)
# %%
revs.write_csv("data/reviews_filtered.csv.gz", compression="gzip")
# %%
revs = pl.read_csv("data/reviews_filtered.csv")
print(revs.shape)
# %%
needed = [
    "parent_asin",
    "rating",
    "timestamp",
    "verified_purchase",
    "title",
    "text",
]
revs_small = revs.select([c for c in needed if c in revs.columns])
revs_small.write_csv("data/reviews_filtered.csv.gz", compression="gzip")
# %%
revs_small.write_csv("data/reviews_filtered.csv.gz", compression="gzip")
# %%
# TODO: Join the reviews onto each corresponding product in the meta dataset, and then save the resulting dataset to a CSV file. 
data = meta.join(revs, on="parent_asin", how="inner")

# %%
data = data.drop([column for column in ("features", "description") if column in meta.columns])

# %%
print(data.shape)
data = data.filter(pl.col("verified_purchase") == True)
data = data.rename({"title_right": "review_title"})
print(data.shape)
# %%
verified_asins = (
    data.group_by("parent_asin")
        .len(name="review_count")
        .filter(pl.col("review_count") > 100)
        .get_column("parent_asin")
)

data = data.filter(pl.col("parent_asin").is_in(verified_asins))
print(data.shape)
# %%
data = data.sort("parent_asin")
print(data.head())
# %%
print(data.group_by("title")
    .len(name="product_review_count")
    .sort("product_review_count", descending=True)
    .head(10))

# %%
with pl.Config(tbl_rows=-1):
    print(data.select(pl.col("categories").explode())
            .drop_nulls()
            .group_by("categories")
            .len(name="count")
            .sort("count", descending=True)
            .head(40))
# %%
wanted = [
    "Surveillance Cameras",
    "Camera Cases",
    "Digital Cameras",
    "Camera Lenses",
    "Camera Batteries"
]

data = (
    data.with_columns(
        pl.col("title").str.split(" ").alias("title_words"),
        pl.from_epoch(pl.col("timestamp"), time_unit="ms").alias("timestamp"),
        pl.col("price").cast(pl.Float64, strict=False)
    
    )
    .filter(
        pl.col("categories")
        .list.eval(pl.element().is_in(wanted))
        .list.any()
    )
)

# %%
scams = data.filter(
        pl.col("categories")
          .list.eval(pl.element() == "Surveillance Cameras")
          .list.any()
    )
cases = data.filter(
        pl.col("categories")
          .list.eval(pl.element() == "Camera Cases")
          .list.any()
    )
dcams = data.filter(
        pl.col("categories")
          .list.eval(pl.element() == "Digital Cameras")
          .list.any()
    )
lenses = data.filter(
        pl.col("categories")
          .list.eval(pl.element() == "Camera Lenses")
          .list.any()
    )
batteries = data.filter(
        pl.col("categories")
          .list.eval(pl.element() == "Camera Batteries")
          .list.any()
    )

scams_count = (
    scams.group_by("title")
         .len(name="count")
         .sort("count", descending=True)
)
cases_count = (
    cases.group_by("title")
         .len(name="count")
         .sort("count", descending=True)
)
dcams_count = (
    dcams.group_by("title")
         .len(name="count")
         .sort("count", descending=True)
)
lenses_count = (
    lenses.group_by("title")
         .len(name="count")
         .sort("count", descending=True)
)
batteries_count = (
    batteries.group_by("title")
             .len(name="count")
             .sort("count", descending=True)
)

# %%
print(scams_count.head())
print(cases_count.head())
print(dcams_count.head())
print(lenses_count.head())
print(batteries_count.head())
# %%
dcams_prods = (
    dcams.group_by(["title", "parent_asin"])
         .agg(
             pl.col("rating").mean().alias("avg_rating"),
             pl.len().alias("count"),
         )
         .sort("count", descending=True)
)
dcams1 = dcams.filter(pl.col('parent_asin')==dcams_prods[0,'parent_asin']).sort('timestamp')
dcams2 = dcams.filter(pl.col('parent_asin')==dcams_prods[1,'parent_asin']).sort('timestamp')
dcams3 = dcams.filter(pl.col('parent_asin')==dcams_prods[2,'parent_asin']).sort('timestamp')
# %%
rating_counts = (
    dcams.group_by("rating")
         .len(name="count")
         .sort("rating")
)

plt.bar(
    rating_counts["rating"].to_list(),
    rating_counts["count"].to_list(),
    width=0.7,
)
plt.xticks([1, 2, 3, 4, 5])
plt.xlabel("Rating")
plt.ylabel("Number of reviews")
plt.title("Rating distribution for Digital Cameras")
plt.grid(axis="y", alpha=0.3)
plt.show()

# %%
polar = dcams_prods.filter(
    pl.col("title").str.contains("Polaroid", literal=True, strict=False)
)


# %%
polar1 = dcams.filter(pl.col('parent_asin')=='B008GVXL1A').sort('timestamp')
df = (
    polar1
    .with_columns(pl.col("rating").cast(pl.Float64, strict=False))
    .drop_nulls(["timestamp", "rating"])
    .sort("timestamp")
)

yearly = (
    df.group_by_dynamic("timestamp", every="1y")
      .agg(
          pl.col("rating").mean().alias("avg"),
          pl.col("rating").std().alias("std"),
          pl.len().alias("n"),
          (pl.col("rating") <= 3).mean().alias("low_rating_count"),
      )
      .with_columns(pl.col("std").fill_null(0))
      .with_columns(
          (pl.col("avg") - pl.col("std")).clip(1, 5).alias("lo"),
          (pl.col("avg") + pl.col("std")).clip(1, 5).alias("hi"),
      )
      .sort("timestamp")
)

x = yearly["timestamp"].to_list()

fig, ax1 = plt.subplots(figsize=(10, 5))
ax2 = ax1.twinx()

bars = ax2.bar(
    x,
    yearly["low_rating_count"].to_list(),
    width=250,  # days; suitable for yearly bins
    color="tab:orange",
    alpha=0.25,
    label="Reviews rated 3 or below",
)
ax2.set_ylabel("Reviews rated 3 or below")

line, = ax1.plot(
    x, yearly["avg"].to_list(),
    color="tab:blue", linewidth=2.5, label="Mean rating"
)
band = ax1.fill_between(
    x, yearly["lo"].to_list(), yearly["hi"].to_list(),
    color="tab:blue", alpha=0.2, label="±1 std"
)

ax1.set_ylim(1, 5)
ax1.set_xlabel("Year")
ax1.set_ylabel("Rating")
ax1.set_title("Average rating and low-rating review count over time")
ax1.xaxis.set_major_locator(mdates.YearLocator())
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax1.grid(alpha=0.3)

ax1.legend([line, band, bars],
           ["Mean rating", "±1 std", "Reviews rated 3 or below"])
plt.tight_layout()
plt.show()

# %%
reviews = (
    polar1
    .select("parent_asin", "timestamp", "rating")
    .with_columns(
        pl.col("rating").cast(pl.Float64, strict=False)
    )
    .drop_nulls(["parent_asin", "timestamp", "rating"])
    .sort(["parent_asin", "timestamp"])
)

followup_rows = []
event_id = 0

for product in reviews.partition_by("parent_asin", maintain_order=True):
    rows = list(product.select("timestamp", "rating").iter_rows())
    times = [timestamp for timestamp, _ in rows]
    ratings = [rating for _, rating in rows]

    i = 0
    while i < len(rows):
        if ratings[i] > 3:
            i += 1
            continue

        start = times[i]
        end = start + timedelta(days=30)

        # Keep reviews after the negative review and before day 30.
        first = bisect_right(times, start, lo=i + 1)
        stop = bisect_left(times, end, lo=first)

        for j in range(first, stop):
            followup_rows.append({
                "event_id": event_id,
                "day": (times[j] - start).days,
                "rating": ratings[j],
            })

        event_id += 1
        # Look for the next negative review after this product's window ends.
        i = max(i + 1, bisect_left(times, end, lo=i + 1))

followups = pl.DataFrame(
    followup_rows,
    schema={
        "event_id": pl.Int64,
        "day": pl.Int64,
        "rating": pl.Float64,
    },
)

daily = (
    followups.group_by("day")
        .agg(
            pl.col("rating").mean().alias("avg_rating"),
            pl.len().alias("review_count"),
        )
)

# Include all 30 days so the rolling window follows calendar days.
daily = (
    pl.DataFrame({"day": range(30)})
        .join(daily, on="day", how="left")
        .with_columns(pl.col("review_count").fill_null(0))
        .with_columns(
            pl.col("avg_rating")
              .rolling_mean(window_size=2, min_samples=1)
              .alias("rolling_2day_avg")
        )
)

days = daily["day"].to_list()
avg = daily["rolling_2day_avg"].to_list()
counts = daily["review_count"].to_list()

fig, ax1 = plt.subplots(figsize=(11, 6))
ax2 = ax1.twinx()

ax2.bar(days, counts, width=0.7, alpha=0.2, color="gray", label="Review count")
ax2.set_ylabel("Number of follow-up ratings")

line, = ax1.plot(days, avg, marker="o", label="2-day rolling average")
ax1.set_xlabel("Days after negative review")
ax1.set_ylabel("Average follow-up rating")
ax1.set_title("Overall ratings after negative reviews")
ax1.set_xticks(range(0, 30, 2))
ax1.set_ylim(1, 5)
ax1.grid(alpha=0.3)

bars, labels = ax2.get_legend_handles_labels()
ax1.legend([line, *bars], ["2-day rolling average", *labels])

fig.tight_layout()
plt.show()

# %%




# %%
product_reviews = (
    revs.filter(pl.col("parent_asin") == "B08RLW7918")
        .with_columns(
            pl.from_epoch(pl.col("timestamp"), time_unit="ms").alias("timestamp"),
            pl.col("rating").cast(pl.Float64, strict=False),
        )
        .drop_nulls(["timestamp", "rating"])
        .sort("timestamp")
)

yearly = (
    product_reviews.group_by_dynamic("timestamp", every="1y")
        .agg(
            pl.col("rating").mean().alias("avg_rating"),
            pl.len().alias("review_count"),
        )
        .sort("timestamp")
)

fig, ax1 = plt.subplots(figsize=(10, 5))

# Review count as faint bars on the secondary axis
ax2 = ax1.twinx()
ax2.bar(yearly["timestamp"].to_list(), yearly["review_count"].to_list(),
        width=250, color="lightgray", alpha=0.6, zorder=1)
ax2.set_ylabel("Number of reviews", color="gray")
ax2.tick_params(axis="y", colors="gray")

# Average rating line on top
ax1.set_zorder(ax2.get_zorder() + 1)
ax1.patch.set_visible(False)
ax1.plot(yearly["timestamp"].to_list(), yearly["avg_rating"].to_list(),
         color="tab:blue", linewidth=2.5)
ax1.set_ylabel("Average rating")
ax1.set_ylim(1, 5)
ax1.set_xlabel("Year")
ax1.grid(alpha=0.3)
ax1.xaxis.set_major_locator(mdates.YearLocator())
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

plt.title("Average yearly rating for B00AJWLUEE")
plt.tight_layout()
plt.show() 

# %% 
