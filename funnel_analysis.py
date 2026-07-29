"""
Funnel Drop-off Analysis
Fobes Skill Itech Pvt Ltd - Technical Assessment

Approach

While exploring the data I noticed most users only have one or two rows
logged, not one row per stage they actually went through. For example,
96 users have a "details_filled" event, but 50 of them have no
"signup_started" row at all, even though you can't fill in details
without starting signup first. That step just wasn't logged for them.

If I counted raw rows per step and compared them stage to stage, it
would make drop-off look way worse than it really is, since a lot of
that "loss" is just missing event logs, not people actually leaving.

So instead, I look at each user's furthest logged stage and treat that
as proof they passed through everything before it too, even if those
earlier events weren't individually recorded. That reconstructed number
is what the main table below reports. I kept the raw counts next to it
so you can see the gap for yourself.
"""

import pandas as pd
import matplotlib.pyplot as plt

INPUT_CSV = "/mnt/user-data/uploads/funnel_events_sample.csv"

STEPS = [
    "visited_site",
    "signup_started",
    "details_filled",
    "email_verified",
    "purchase_completed",
]
STEP_LABELS = {
    "visited_site": "Visited Site",
    "signup_started": "Signup Started",
    "details_filled": "Details Filled",
    "email_verified": "Email Verified",
    "purchase_completed": "Purchase Completed",
}


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    before = len(df)
    df = df.drop_duplicates(subset=["user_id", "step"])
    after = len(df)
    if before != after:
        print(f"Dropped {before - after} duplicate user/step rows.")
    return df


def build_funnel(df: pd.DataFrame) -> pd.DataFrame:
    rank = {s: i for i, s in enumerate(STEPS)}
    df = df.copy()
    df["rank"] = df["step"].map(rank)

    # Raw (naive) unique users per step, from the log as-is
    raw_counts = df.groupby("step")["user_id"].nunique().reindex(STEPS).fillna(0).astype(int)

    # Reconstructed funnel: a user "reached" stage i if their furthest
    # logged stage is >= i
    furthest = df.groupby("user_id")["rank"].max()
    reached_counts = pd.Series(
        {s: (furthest >= rank[s]).sum() for s in STEPS}
    ).reindex(STEPS)

    out = pd.DataFrame({
        "stage": [STEP_LABELS[s] for s in STEPS],
        "raw_logged_users": raw_counts.values,
        "users_reached": reached_counts.values,
    })
    out["conversion_pct"] = (
        out["users_reached"] / out["users_reached"].iloc[0] * 100
    ).round(1)
    out["pct_of_previous_stage"] = (
        out["users_reached"] / out["users_reached"].shift(1) * 100
    ).round(1)
    out.loc[0, "pct_of_previous_stage"] = 100.0
    out["drop_off_pct"] = (100 - out["pct_of_previous_stage"]).round(1)
    out["users_lost"] = out["users_reached"].shift(1) - out["users_reached"]
    out.loc[0, "users_lost"] = 0
    out["users_lost"] = out["users_lost"].astype(int)
    return out


def flag_biggest_dropoff(funnel: pd.DataFrame):
    later_stages = funnel.iloc[1:]  # skip stage 0, which has no prior stage
    worst_by_pct = later_stages.loc[later_stages["drop_off_pct"].idxmax()]
    worst_by_count = later_stages.loc[later_stages["users_lost"].idxmax()]

    print("\n=== Automated drop-off flag ===")
    print(
        f"Biggest drop-off by RATE: {worst_by_pct['stage']} "
        f"({worst_by_pct['drop_off_pct']}% of the previous stage's users did not continue, "
        f"{int(worst_by_pct['users_lost'])} users lost)"
    )
    print(
        f"Biggest drop-off by VOLUME: {worst_by_count['stage']} "
        f"({int(worst_by_count['users_lost'])} users lost, "
        f"{worst_by_count['drop_off_pct']}% drop-off)"
    )
    return worst_by_pct, worst_by_count


def time_to_convert(df: pd.DataFrame):
    pivot = df.pivot_table(index="user_id", columns="step", values="timestamp", aggfunc="first")
    pivot = pivot.reindex(columns=STEPS)
    print("\n=== Average time-to-convert between consecutive stages ===")
    print("(only computable for users who have BOTH timestamps logged)")
    for i in range(len(STEPS) - 1):
        a, b = STEPS[i], STEPS[i + 1]
        both = pivot[[a, b]].dropna()
        if len(both) == 0:
            print(f"{STEP_LABELS[a]} -> {STEP_LABELS[b]}: no users with both events logged (n=0)")
            continue
        diff_min = (both[b] - both[a]).dt.total_seconds() / 60
        print(
            f"{STEP_LABELS[a]} -> {STEP_LABELS[b]}: "
            f"n={len(both)}, avg={diff_min.mean():.1f} min, median={diff_min.median():.1f} min"
        )


def segment_comparison(df: pd.DataFrame):
    # Illustrative segmentation only: split users by odd/even numeric ID.
    # (No real segment field exists in the source data.)
    rank = {s: i for i, s in enumerate(STEPS)}
    df = df.copy()
    df["rank"] = df["step"].map(rank)
    df["uid_num"] = df["user_id"].str.extract(r"(\d+)").astype(int)
    df["segment"] = df["uid_num"].apply(lambda n: "Segment A (even ID)" if n % 2 == 0 else "Segment B (odd ID)")

    print("\n=== Segment comparison (illustrative: odd vs even user_id) ===")
    for seg, sub in df.groupby("segment"):
        furthest = sub.groupby("user_id")["rank"].max()
        total = furthest.index.nunique()
        purchased = (furthest == rank["purchase_completed"]).sum()
        rate = purchased / total * 100 if total else 0
        print(f"{seg}: {total} users, {purchased} reached purchase ({rate:.1f}%)")


def plot_funnel(funnel: pd.DataFrame, out_path: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(funnel["stage"], funnel["users_reached"], color="#4C72B0")
    for bar, pct in zip(bars, funnel["conversion_pct"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 3,
            f"{int(bar.get_height())}\n({pct}%)",
            ha="center", va="bottom", fontsize=9,
        )
    ax.set_ylabel("Unique users reached")
    ax.set_title("Signup / Checkout Funnel")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved chart to {out_path}")


def main():
    df = load_data(INPUT_CSV)
    funnel = build_funnel(df)

    print("=== Funnel summary ===")
    print(funnel.to_string(index=False))

    flag_biggest_dropoff(funnel)
    time_to_convert(df)
    segment_comparison(df)
    plot_funnel(funnel, "/mnt/user-data/outputs/funnel_chart.png")

    funnel.to_csv("/mnt/user-data/outputs/funnel_summary.csv", index=False)
    print("\nSaved table to /mnt/user-data/outputs/funnel_summary.csv")


if __name__ == "__main__":
    main()
