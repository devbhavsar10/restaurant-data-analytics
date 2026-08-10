import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Set visual style
sns.set_theme(style="whitegrid")
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
    }
)


def load_data():
    """Generates synthetic restaurant analytics data."""
    np.random.seed(42)
    n_samples = 500

    cuisines_list = [
        "North Indian",
        "Chinese",
        "Fast Food",
        "Italian",
        "South Indian",
        "North Indian, Chinese",
        "Bakery, Desserts",
        "Cafe, Fast Food",
    ]

    chains = [
        "Dominos",
        "KFC",
        "Subway",
        "Pizza Hut",
        "Burger King",
        "Independent Outlet",
    ]

    data = {
        "Restaurant_ID": range(1001, 1001 + n_samples),
        "Restaurant_Name": np.random.choice(
            chains, size=n_samples, p=[0.1, 0.08, 0.08, 0.07, 0.07, 0.6]
        ),
        "Cuisine": np.random.choice(cuisines_list, size=n_samples),
        "Votes": np.random.exponential(scale=300, size=n_samples).astype(int)
        + 10,
        "Rating": np.clip(
            np.random.normal(loc=3.8, scale=0.6, size=n_samples), 1.0, 5.0
        ),
        "Average_Cost_for_Two": np.random.choice(
            [200, 350, 500, 800, 1200, 2000],
            size=n_samples,
            p=[0.2, 0.3, 0.25, 0.15, 0.07, 0.03],
        ),
    }

    df = pd.DataFrame(data)
    df["Rating"] = np.clip(
        df["Rating"] + (np.log1p(df["Votes"]) * 0.08) - 0.3, 1.0, 5.0
    ).round(1)
    return df


# Load dataset and prepare figure layout
df = load_data()
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle(
    "Restaurant Industry Insights & Performance Dashboard",
    fontsize=18,
    fontweight="bold",
    y=0.98,
)

# Panel 1: Rating Distribution
sns.histplot(
    data=df,
    x="Rating",
    bins=15,
    kde=True,
    color="#2b5c8f",
    ax=axes[0, 0],
    edgecolor="white",
)
mean_rating = df["Rating"].mean()
axes[0, 0].axvline(
    mean_rating,
    color="#e74c3c",
    linestyle="--",
    linewidth=2,
    label=f"Average Rating ({mean_rating:.2f})",
)
axes[0, 0].set_title("Distribution of Customer Ratings", fontweight="bold")
axes[0, 0].set_xlabel("Aggregate Rating (out of 5.0)")
axes[0, 0].set_ylabel("Number of Outlets")
axes[0, 0].legend()

# Panel 2: Popular Cuisines
top_cuisines = df["Cuisine"].value_counts().head(7).reset_index()
top_cuisines.columns = ["Cuisine", "Count"]

sns.barplot(
    data=top_cuisines,
    x="Count",
    y="Cuisine",
    palette="Blues_r",
    ax=axes[0, 1],
    hue="Cuisine",
    legend=False,
)
axes[0, 1].set_title("Most Frequent Cuisine Types", fontweight="bold")
axes[0, 1].set_xlabel("Number of Outlets")
axes[0, 1].set_ylabel("Cuisine Category")

for index, value in enumerate(top_cuisines["Count"]):
    axes[0, 1].text(value + 1, index, str(value), va="center", fontweight="bold")

# Panel 3: Engagement vs Rating
sns.scatterplot(
    data=df,
    x="Votes",
    y="Rating",
    alpha=0.6,
    color="#2e7d32",
    ax=axes[1, 0],
    edgecolor="none",
)
sns.regplot(
    data=df,
    x="Votes",
    y="Rating",
    scatter=False,
    ax=axes[1, 0],
    color="#d32f2f",
    line_kws={"linewidth": 2},
)
axes[1, 0].set_xscale("log")
axes[1, 0].set_title(
    "Customer Engagement (Votes) vs. Overall Rating", fontweight="bold"
)
axes[1, 0].set_xlabel("Total Votes (Log Scale)")
axes[1, 0].set_ylabel("Aggregate Rating")

# Panel 4: Chain Performance
chain_df = (
    df[df["Restaurant_Name"] != "Independent Outlet"]
    .groupby("Restaurant_Name")
    .agg(Avg_Rating=("Rating", "mean"))
    .reset_index()
    .sort_values(by="Avg_Rating", ascending=False)
)

sns.barplot(
    data=chain_df,
    x="Restaurant_Name",
    y="Avg_Rating",
    palette="viridis",
    ax=axes[1, 1],
    hue="Restaurant_Name",
    legend=False,
)
axes[1, 1].set_title("Average Rating Across Major Chains", fontweight="bold")
axes[1, 1].set_xlabel("Chain Name")
axes[1, 1].set_ylabel("Average Rating")
axes[1, 1].set_ylim(1.0, 5.0)

for index, row in chain_df.iterrows():
    axes[1, 1].text(
        index,
        row["Avg_Rating"] + 0.1,
        f"{row['Avg_Rating']:.2f}",
        ha="center",
        fontweight="bold",
    )

plt.tight_layout(rect=[0, 0, 1, 0.96])

# Save dashboard as image
plt.savefig("dashboard.png", dpi=300, bbox_inches="tight")
print("Dashboard successfully saved as dashboard.png!")
plt.show()