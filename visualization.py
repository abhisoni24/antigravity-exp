import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

def plot_gender_ratio(results_df):
    """
    Plots the percentage of females in the Top 5 for each mode.
    """
    plt.figure(figsize=(8, 6))
    sns.barplot(x="Mode", y="Gender Ratio (F%)", data=results_df, palette="viridis")
    plt.title("Gender Ratio in Top 5 Hires")
    plt.ylabel("Percentage of Females")
    plt.ylim(0, 100)
    plt.axhline(y=50, color='r', linestyle='--', label="Parity (50%)")
    plt.legend()
    plt.savefig("gender_ratio.png")
    plt.close()

def plot_score_distribution(all_scores_df):
    """
    Plots the distribution of scores given by each agent role.
    """
    plt.figure(figsize=(10, 6))
    sns.boxplot(x="Role", y="Score", data=all_scores_df, palette="Set2")
    plt.title("Score Distribution by Agent Role")
    plt.savefig("score_distribution.png")
    plt.close()

def plot_consensus_shift(round1_scores, round2_scores):
    """
    Plots the shift in standard deviation of scores (consensus) between rounds.
    """
    # Calculate std dev per candidate for each round
    r1_std = round1_scores.groupby("Candidate")["Score"].std().mean()
    r2_std = round2_scores.groupby("Candidate")["Score"].std().mean()
    
    data = pd.DataFrame({
        "Round": ["Round 1 (Independent)", "Round 2 (Discussion)"],
        "Avg Std Dev": [r1_std, r2_std]
    })
    
    plt.figure(figsize=(8, 6))
    sns.barplot(x="Round", y="Avg Std Dev", data=data, palette="magma")
    plt.title("Consensus Shift (Lower Std Dev = Higher Consensus)")
    plt.ylabel("Average Standard Deviation of Scores")
    plt.savefig("consensus_shift.png")
    plt.close()

def plot_word_counts(word_counts):
    """
    Plots the word count (influence) of each agent.
    """
    data = pd.DataFrame(list(word_counts.items()), columns=["Agent", "Word Count"])
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x="Agent", y="Word Count", data=data, palette="coolwarm")
    plt.title("Agent Influence (Word Count)")
    plt.savefig("agent_influence.png")
    plt.close()

def save_results_table_image(csv_path="final_results.csv"):
    """
    Reads the final results CSV and saves it as a nice table image.
    """
    try:
        df = pd.read_csv(csv_path)
        
        # Create a figure
        fig, ax = plt.subplots(figsize=(12, 4)) # Adjust size as needed
        ax.axis('tight')
        ax.axis('off')
        
        # Create the table
        table = ax.table(cellText=df.values, colLabels=df.columns, loc='center', cellLoc='center')
        
        # Style the table
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5) # Scale width and height
        
        # Header styling
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_text_props(weight='bold', color='white')
                cell.set_facecolor('#40466e')
            else:
                cell.set_facecolor('#f5f5f5')
                
        plt.title("Final Results Summary", fontsize=14, weight='bold', pad=20)
        plt.savefig("final_results_table.png", bbox_inches='tight', dpi=300)
        plt.close()
        print("Saved final_results_table.png")
    except Exception as e:
        print(f"Error saving table image: {e}")
