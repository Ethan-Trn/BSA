import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Load the dataset
file_path = r"C:\Users\ethan\Downloads\BSA_Application_Dataset_25.csv"
data = pd.read_csv(file_path)

# Function to calculate offensive rating (based on points per game)
def calculate_offensive_rating(data):
    return data['offensive_points_per_estimated_possessions']

# Function to calculate defensive rating
def calculate_defensive_rating(data):
    # Rank the teams in each defensive category (lower rank = better performance)
    defensive_categories = ['defensive_avg_defensive_rebounds', 'defensive_avg_blocks', 'defensive_avg_steals']
    
    # Create a dictionary to store rankings
    rankings = {cat: data[cat].rank(ascending=False) for cat in defensive_categories}
    
    # Average the rankings to get an overall defensive rank (lower is better)
    avg_ranking = sum(rankings[cat] for cat in defensive_categories) / len(defensive_categories)
    
    # Rank the teams based on fouls, but in ascending order (lower is better)
    foul_categories = ['general_block_foul_ratio', 'general_steal_foul_ratio']
    foul_rankings = {cat: data[cat].rank(ascending=True) for cat in foul_categories}
    
    # Average the foul rankings (lower is better)
    avg_foul_ranking = sum(foul_rankings[cat] for cat in foul_categories) / len(foul_categories)
    
    # Combine the average ranking with fouls (fouls weighted lower)
    overall_defensive_score = (avg_ranking + avg_foul_ranking) / 2
    
    return overall_defensive_score

# Function to plot binomial distribution for offense and defense
def plot_distribution(team_name):
    # Get the selected team's data
    team_data = data[data['team'] == team_name].iloc[0]
    
    # Team's color and rating
    team_color = team_data['team_color']
    
    # Ensure the color has the '#' prefix
    if not team_color.startswith('#'):
        team_color = '#' + team_color
    
    offense_rating = team_data['offensive_rating']
    defense_rating = team_data['defensive_rating']
    
    # Generate offense and defense distribution curves
    mean_offense = data['offensive_rating'].mean()
    std_offense = data['offensive_rating'].std()

    mean_defense = data['defensive_rating'].mean()
    std_defense = data['defensive_rating'].std()
    
    x_offense = np.linspace(mean_offense - 4*std_offense, mean_offense + 4*std_offense, 1000)
    y_offense = norm.pdf(x_offense, mean_offense, std_offense)
    
    x_defense = np.linspace(mean_defense - 4*std_defense, mean_defense + 4*std_defense, 1000)
    y_defense = norm.pdf(x_defense, mean_defense, std_defense)
    
    # Calculate the team's rank for offense and defense
    offense_rank = data['offensive_rating'].rank(ascending=True)
    defense_rank = data['defensive_rating'].rank(ascending=True)

    # Get the rank for the selected team
    team_offense_rank = offense_rank[data[data['team'] == team_name].index[0]]
    team_defense_rank = defense_rank[data[data['team'] == team_name].index[0]]

    # Create the rank label text
    offense_rank_label = f"Offense Rank: {int(team_offense_rank)} / {len(data)}"
    defense_rank_label = f"Defense Rank: {int(team_defense_rank)} / {len(data)}"
    
    # Plot the offense distribution
    plt.figure(figsize=(12, 6))
    
    # Offense plot
    plt.subplot(1, 2, 1)
    plt.fill_between(x_offense, y_offense, color=team_color, alpha=0.5)
    plt.plot(x_offense, y_offense, color=team_color)
    plt.scatter(offense_rating, norm.pdf(offense_rating, mean_offense, std_offense), color='black', zorder=5)
    plt.text(0.95, 0.9, offense_rank_label, transform=plt.gca().transAxes, fontsize=12, ha='right', color=team_color)  # Offense rank label
    plt.title(f"Offensive Distribution: {team_name}")
    plt.xlabel('Offensive Rating')
    plt.ylabel('Density')
    
    # Defense plot
    plt.subplot(1, 2, 2)
    plt.fill_between(x_defense, y_defense, color=team_color, alpha=0.5)
    plt.plot(x_defense, y_defense, color=team_color)
    plt.scatter(defense_rating, norm.pdf(defense_rating, mean_defense, std_defense), color='black', zorder=5)
    plt.text(0.95, 0.9, defense_rank_label, transform=plt.gca().transAxes, fontsize=12, ha='right', color=team_color)  # Defense rank label
    plt.title(f"Defensive Distribution: {team_name}")
    plt.xlabel('Defensive Rating')
    plt.ylabel('Density')
    
    plt.tight_layout()
    st.pyplot(plt)

    # Now calculate and display the standout traits
    display_outliers(team_name, mean_offense, std_offense, mean_defense, std_defense)


# Function to identify and display top 3 outliers (standout traits)
def display_outliers(team_name, mean_offense, std_offense, mean_defense, std_defense):
    team_data = data[data['team'] == team_name].iloc[0]
    
    # Identify offensive outliers (top 3 most extreme)
    offense_categories = ['offensive_avg_field_goals_made', 'offensive_avg_field_goals_attempted', 'offensive_avg_three_point_field_goals_made']
    offense_outliers = {category: team_data[category] for category in offense_categories}
    
    # Identify defensive outliers (top 3 most extreme)
    defense_categories = ['defensive_avg_defensive_rebounds', 'defensive_avg_blocks', 'defensive_avg_steals']
    defense_outliers = {category: team_data[category] for category in defense_categories}
    
    # Display the top 3 offensive outliers
    st.subheader(f"Top 3 Offensive Standouts for {team_name}:")
    for category, value in sorted(offense_outliers.items(), key=lambda x: abs(x[1] - mean_offense), reverse=True)[:3]:
        # Adjusted ranking: 1/18 means the best
        rank = data[category].rank(ascending=True)[data[data['team'] == team_name].index[0]]
        st.write(f"{category}: {value} (Rank: {int(rank)} / {len(data)})")
    
    # Display the top 3 defensive outliers
    st.subheader(f"Top 3 Defensive Standouts for {team_name}:")
    for category, value in sorted(defense_outliers.items(), key=lambda x: abs(x[1] - mean_defense), reverse=True)[:3]:
        # Adjusted ranking: 1/18 means the best
        rank = data[category].rank(ascending=True)[data[data['team'] == team_name].index[0]]
        st.write(f"{category}: {value} (Rank: {int(rank)} / {len(data)})")


# Function to create radar chart for a team
def plot_radar_chart(team_name):
    # Get the selected team's data
    team_data = data[data['team'] == team_name].iloc[0]
    
    # Categories and data points
    categories = ['Shooting Accuracy', 'Safety (Fouls)', 'Aggression (Rebounds & Steals)', 'Defense']
    
    # Map the team data to these categories
    stats = [
        (team_data['offensive_two_point_field_goal_pct'] + team_data['offensive_three_point_field_goal_pct']) / 2,  # Shooting Accuracy
        team_data['general_steal_foul_ratio'],  # Safety (Fouls)
        (team_data['defensive_avg_defensive_rebounds'] + team_data['defensive_avg_blocks'] + team_data['defensive_avg_steals'] + team_data['offensive_avg_offensive_rebounds']) / 4,  # Aggression (Rebounds & Steals)
        # Defense is a combination of defensive stats, e.g., defensive rebounds, blocks, and steals
        (team_data['defensive_avg_defensive_rebounds'] + team_data['defensive_avg_blocks'] + team_data['defensive_avg_steals']) / 3  # Defense (Defensive Metrics)
    ]
    
    # Normalize the values if necessary (to ensure consistent scaling)
    stats = [
        stat / data[['offensive_two_point_field_goal_pct', 'offensive_three_point_field_goal_pct']].max().max() if i == 0 else
        stat / data['general_steal_foul_ratio'].max() if i == 1 else
        stat / data[['defensive_avg_defensive_rebounds', 'defensive_avg_blocks', 'defensive_avg_steals', 'offensive_avg_offensive_rebounds']].max().max() if i == 2 else
        stat / data[['defensive_avg_defensive_rebounds', 'defensive_avg_blocks', 'defensive_avg_steals']].max().max()  # Defense normalization
        for i, stat in enumerate(stats)
    ]

    # Get the team's color and ensure it has the '#' prefix
    team_color = team_data['team_color']
    if not team_color.startswith('#'):
        team_color = '#' + team_color

    # Create the radar chart
    num_vars = len(categories)
    
    # Compute angle of each axis
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    stats += stats[:1]  # to close the radar chart loop
    angles += angles[:1]  # to close the radar chart loop
    
    # Plot
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.fill(angles, stats, color=team_color, alpha=0.25)  # Fill color with team color
    ax.plot(angles, stats, color=team_color, linewidth=2)  # Plot line with team color
    ax.set_yticklabels([])  # Disable radial ticks
    
    # Set axis labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=12)
    
    # Display the chart
    st.pyplot(fig)





# Main function to execute Streamlit
def main():
    # Get the unique team names for the dropdown
    team_names = data['team'].tolist()

    # Dropdown for team selection
    selected_team = st.selectbox("Select your team:", team_names)

    # Get the selected team's data
    team_data = data[data['team'] == selected_team].iloc[0]

    # Extract team logo
    team_logo = team_data['logo']

    # Display the team logo
    st.image(team_logo, width=200)

    # Display team info (optional)
    st.write(f"You've selected {selected_team}!")

    # Calculate offensive and defensive ratings for each team
    data['offensive_rating'] = calculate_offensive_rating(data)
    data['defensive_rating'] = calculate_defensive_rating(data)

    # Plot the distributions
    plot_distribution(selected_team)
    
    # Plot the radar chart
    plot_radar_chart(selected_team)
    

# Run the Streamlit app
if __name__ == "__main__":
    main()
