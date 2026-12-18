

import warnings

from tables import UnclosedFileWarning
from cox.readers import CollectionReader
import pandas as pd
from scipy import stats
import json

# Suppress PyTables exit warnings
warnings.filterwarnings("ignore", category=UnclosedFileWarning)

def read_results(path):
    """
    Reads results from a specified path using CollectionReader.
    
    Args:
        path (str): Path to the directory containing the 'agents' folder.

    Returns:
        tuple: A tuple containing the metadata DataFrame and the results DataFrame.
    """
    reader = CollectionReader(path)
    
    # 1. Fetch metadata and final evaluation rewards
    df_meta = reader.df("metadata")
    df_res = reader.df("final_results")
        
    return df_meta, df_res



def display_results(df_meta, df_res, cols_to_show, path=None):
    """
    Displays the merged results and relevant hyperparameter toggles.
    
    Args:
        df_meta (pd.DataFrame): Metadata DataFrame containing hyperparameters.
        df_res (pd.DataFrame): Results DataFrame containing evaluation metrics.
        cols_to_show (list): List of columns to display.
    """
    # Merge on exp_id
    df = pd.merge(df_meta, df_res, on="exp_id")
    output_dir = ""
    
    if path:
        print(f"Results from path: {path}")
        output_dir = "/".join(path.split("/")[:-1])  # Get the second last part of the path for output directory
    
    mean = df["5_rewards"].mean()
    print(f"Mean of 5_rewards: {mean:.4f}")
    
    ci = stats.t.interval(
        confidence=0.95,
        df=len(df["5_rewards"]) - 1,
        loc=mean,
        scale=stats.sem(df["5_rewards"])
    )

    # Normality test
    stat, p_val = stats.shapiro(df["5_rewards"])
    print(f"95% CI: {ci}, Shapiro p-value: {p_val:.4f}")
    
    # Display relevant columns
    # print(df[cols_to_show].sort_values(by="5_rewards", ascending=False).to_string(index=False))
    
    data = {
        "mean": mean,
        "ci": ci,
        "shapiro_p_value": p_val,
    }
    
    with open(f"{output_dir}/output.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    
    
    

def write_results_to_csv(df, output_path="merged_results.csv"):
    """
    Merges metadata and results DataFrames and writes to a CSV file.
    
    Args:
        df (pd.DataFrame): Merged DataFrame containing metadata and results.
        output_path (str): Path to save the merged CSV file.
    """
    # Write to CSV
    df.to_csv(output_path, index=False)
    print(f"Merged results written to {output_path}")

# 2. Merge on exp_id


if __name__ == "__main__":
    # Specify the path to the 'agents' folder
    paths = ["results/trpo_plus_clipgradnorm/trpo_plus_walker/agents", "results/trpo_plus_clipgradnorm/trpo_plus_hopper/agents", "results/trpo_plus_clipgradnorm/trpo_plus_humanoid/agents"]
    # paths = ["results/trpo_plus_ant/agents"]
    
    for path in paths:
    
        # Read results
        df_meta, df_res = read_results(path)
        
        df = pd.merge(df_meta, df_res, on="exp_id")
        
        # 3. Inspect available hyperparameter toggles/columns
        print("Columns in metadata:")
        print(list(df_meta.columns))


        print("Columns in result:")
        print(list(df_res.columns))

        # Pick relevant hyperparameter toggle columns (adjust column names based on your output)
        display_cols = ["exp_id", "5_rewards"]
        toggle_cols = ["iteration", "terminated_early"]
        cols_to_show = display_cols + toggle_cols
        
        # Display results in terminal
        display_results(df_meta, df_res, cols_to_show, path)
        
        # Write merged results to CSV
        write_results_to_csv(df, output_path="merged_results.csv")



    

# 5. Example: Average reward grouped by specific optimization/toggle
# Replace 'opt_choice' with whatever toggle column appears in df_meta.columns
# print("\n--- MEAN REWARD PER SETTING ---")
# print(df.groupby('opt_choice')['5_rewards'].agg(['mean', 'std', 'count']))




