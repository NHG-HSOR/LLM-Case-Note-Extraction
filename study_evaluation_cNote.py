import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests


def run_mcnemar_tests_by_config(df_dict, configs, statuses, alpha=0.05):
    """Performs pairwise McNemar's tests across Agent Configurations (1_agent, reflective, 2_agents)

    FOR EACH Model and Code Status category, applying Bonferroni correction for the 3 pairwise comparisons.
    """
    mcnemar_results = []

    # Generate pairwise comparisons between configurations (3 pairs: 1_agent vs reflective, 1_agent vs 2_agents, reflective vs 2_agents)
    config_pairs = []
    for i in range(len(configs)):
        for j in range(i + 1, len(configs)):
            config_pairs.append((configs[i], configs[j]))

    for model_name, df in df_dict.items():
        for status in statuses:
            gt_col = f"GT_{status}"
            if gt_col not in df.columns:
                continue

            # Binary ground truth vector
            y_true = (
                df[gt_col]
                .fillna("No")
                .astype(str)
                .str.strip()
                .map({"Yes": 1, "No": 0})
                .fillna(0)
                .astype(int)
            )

            for cfg1, cfg2 in config_pairs:
                pred_col1 = f"{status}_{cfg1}"
                pred_col2 = f"{status}_{cfg2}"

                if pred_col1 not in df.columns or pred_col2 not in df.columns:
                    continue

                y_pred1 = (
                    df[pred_col1]
                    .fillna("No")
                    .astype(str)
                    .str.strip()
                    .map({"Yes": 1, "No": 0})
                    .fillna(0)
                    .astype(int)
                )

                y_pred2 = (
                    df[pred_col2]
                    .fillna("No")
                    .astype(str)
                    .str.strip()
                    .map({"Yes": 1, "No": 0})
                    .fillna(0)
                    .astype(int)
                )

                # Correctness vectors for McNemar evaluation
                correct_cfg1 = (y_pred1 == y_true).astype(int)
                correct_cfg2 = (y_pred2 == y_true).astype(int)

                # Contingency table for McNemar
                # b: Config 1 correct & Config 2 wrong | c: Config 1 wrong & Config 2 correct
                b = np.sum((correct_cfg1 == 1) & (correct_cfg2 == 0))
                c = np.sum((correct_cfg1 == 0) & (correct_cfg2 == 1))
                a = np.sum((correct_cfg1 == 1) & (correct_cfg2 == 1))
                d = np.sum((correct_cfg1 == 0) & (correct_cfg2 == 0))

                table = [[a, b], [c, d]]

                # Exact binomial test if discordant pairs < 25, else asymptotic chi-square test
                use_exact = (b + c) < 25
                res = mcnemar(table, exact=use_exact, correction=True)

                mcnemar_results.append(
                    {
                        "Model": model_name,
                        "Code_Status": status,
                        "Config_1": cfg1,
                        "Config_2": cfg2,
                        "b_Cfg1_right_Cfg2_wrong": b,
                        "c_Cfg1_wrong_Cfg2_right": c,
                        "Statistic": res.statistic,
                        "p_value_raw": res.pvalue,
                    }
                )

    mcnemar_df = pd.DataFrame(mcnemar_results)

    if not mcnemar_df.empty:
        # Apply Bonferroni correction across the 3 pairwise comparisons per (Model, Code_Status) group
        adjusted_p_values = []
        reject_null = []

        grouped = mcnemar_df.groupby(["Model", "Code_Status"])
        for _, group in grouped:
            raw_p = group["p_value_raw"].values
            reject, p_corr, _, _ = multipletests(
                raw_p, alpha=alpha, method="bonferroni"
            )
            adjusted_p_values.extend(p_corr)
            reject_null.extend(reject)

        mcnemar_df["p_value_bonferroni"] = adjusted_p_values
        mcnemar_df["Significant_Difference"] = reject_null

    return mcnemar_df


def evaluate_all_models(
    results_dir=r"./results",
    summary_output_csv="agent_comparison_summary.csv",
    mcnemar_output_csv="mcnemar_config_comparison.csv",
    plot_output_png="agent_performance_comparison.png",
):

    search_path = os.path.join(results_dir, "mimic_results_*.csv")
    files = [f for f in glob.glob(search_path) if "_progress.csv" not in f]

    if not files:
        print(
            f"❌ Error: No completed benchmark files matching 'mimic_results_*.csv' found in {results_dir}"
        )
        return None

    print(f"📊 Found {len(files)} completed model runs to evaluate:")
    for f in files:
        print(f"  - {os.path.basename(f)}")

    configs = ["1_agent", "reflective", "2_agents"]
    statuses = ["DNR", "DNI", "CMO"]

    report_rows = []
    df_dict = {}

    for file_path in files:
        filename = os.path.basename(file_path)
        model_name = filename.replace("mimic_results_", "").replace(".csv", "")

        try:
            df = pd.read_csv(file_path)
            df_dict[model_name] = df
        except Exception as e:
            print(f"⚠ Skipping {filename} due to read error: {e}")
            continue

        for config in configs:
            time_col = (
                "time_single_agent"
                if config == "1_agent"
                else (
                    "time_reflective_agent"
                    if config == "reflective"
                    else "time_total_2_agents"
                )
            )

            if time_col in df.columns:
                time_values = df[time_col].dropna()
                time_mean, time_median, time_sd = (
                    time_values.mean(),
                    time_values.median(),
                    time_values.std(),
                )
            else:
                time_mean = time_median = time_sd = 0.0

            p_token_col = (
                f"prompt_tokens_{config}"
                if config != "2_agents"
                else "prompt_tokens_total_2_agents"
            )
            c_token_col = (
                f"completion_tokens_{config}"
                if config != "2_agents"
                else "completion_tokens_total_2_agents"
            )

            prompt_values = (
                df[p_token_col].dropna()
                if p_token_col in df.columns
                else pd.Series(dtype=float)
            )
            prompt_mean = prompt_values.mean() if not prompt_values.empty else 0.0
            prompt_median = (
                prompt_values.median() if not prompt_values.empty else 0.0
            )
            prompt_sd = prompt_values.std() if not prompt_values.empty else 0.0

            completion_values = (
                df[c_token_col].dropna()
                if c_token_col in df.columns
                else pd.Series(dtype=float)
            )
            completion_mean = (
                completion_values.mean() if not completion_values.empty else 0.0
            )
            completion_median = (
                completion_values.median()
                if not completion_values.empty
                else 0.0
            )
            completion_sd = (
                completion_values.std() if not completion_values.empty else 0.0
            )

            if p_token_col in df.columns and c_token_col in df.columns:
                total_token_values = df[p_token_col].fillna(0) + df[
                    c_token_col
                ].fillna(0)
                total_mean, total_median, total_sd = (
                    total_token_values.mean(),
                    total_token_values.median(),
                    total_token_values.std(),
                )
            else:
                total_mean = total_median = total_sd = 0.0

            for status in statuses:
                gt_col = f"GT_{status}"
                pred_col = f"{status}_{config}"

                if gt_col not in df.columns or pred_col not in df.columns:
                    continue

                y_true = (
                    df[gt_col]
                    .fillna("No")
                    .astype(str)
                    .str.strip()
                    .map({"Yes": 1, "No": 0})
                    .fillna(0)
                    .astype(int)
                )
                y_pred = (
                    df[pred_col]
                    .fillna("No")
                    .astype(str)
                    .str.strip()
                    .map({"Yes": 1, "No": 0})
                    .fillna(0)
                    .astype(int)
                )

                acc = accuracy_score(y_true, y_pred)
                prec = precision_score(y_true, y_pred, zero_division=0)
                rec = recall_score(y_true, y_pred, zero_division=0)
                f1 = f1_score(y_true, y_pred, zero_division=0)

                tn, fp, fn, tp = confusion_matrix(
                    y_true, y_pred, labels=[0, 1]
                ).ravel()
                kappa = cohen_kappa_score(y_true, y_pred)

                report_rows.append(
                    {
                        "Model": model_name,
                        "Configuration": config,
                        "Code_Status": status,
                        "Accuracy": acc,
                        "Precision": prec,
                        "Recall": rec,
                        "F1_Score": f1,
                        "Kappa": kappa,
                        "TP": tp,
                        "TN": tn,
                        "FP": fp,
                        "FN": fn,
                        "Execution_Time_Mean_Sec": time_mean,
                        "Execution_Time_Median_Sec": time_median,
                        "Execution_Time_SD_Sec": time_sd,
                        "Prompt_Tokens_Mean": prompt_mean,
                        "Prompt_Tokens_Median": prompt_median,
                        "Prompt_Tokens_SD": prompt_sd,
                        "Completion_Tokens_Mean": completion_mean,
                        "Completion_Tokens_Median": completion_median,
                        "Completion_Tokens_SD": completion_sd,
                        "Total_Tokens_Mean": total_mean,
                        "Total_Tokens_Median": total_median,
                        "Total_Tokens_SD": total_sd,
                    }
                )

    summary_df = pd.DataFrame(report_rows)
    summary_df.to_csv(summary_output_csv, index=False)
    print(
        f"\n✅ Comparative metrics table successfully exported to: {summary_output_csv}"
    )

    # Run pairwise McNemar tests comparing architectures within each Model and Code Status
    if df_dict:
        print(
            "\n🧪 Calculating pairwise McNemar's tests across architectures..."
        )
        mcnemar_df = run_mcnemar_tests_by_config(df_dict, configs, statuses)
        mcnemar_df.to_csv(mcnemar_output_csv, index=False)
        print(f"✅ Architecture McNemar results exported to: {mcnemar_output_csv}")

    # Visualization
    try:
        plt.style.use(
            "seaborn-v0_8-whitegrid"
            if "seaborn-v0_8-whitegrid" in plt.style.available
            else "default"
        )
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        sns.barplot(
            data=summary_df,
            x="Model",
            y="Accuracy",
            hue="Configuration",
            ax=axes[0],
            palette="Set2",
        )
        axes[0].set_title(
            "Cross-Model Accuracy by Agentic Configuration",
            fontsize=12,
            fontweight="bold",
            pad=10,
        )
        axes[0].set_ylim(0, 1.05)
        axes[0].tick_params(axis="x", rotation=15)

        sns.barplot(
            data=summary_df,
            x="Model",
            y="F1_Score",
            hue="Configuration",
            ax=axes[1],
            palette="Set2",
        )
        axes[1].set_title(
            "Cross-Model F1-Score by Agentic Configuration",
            fontsize=12,
            fontweight="bold",
            pad=10,
        )
        axes[1].set_ylim(0, 1.05)
        axes[1].tick_params(axis="x", rotation=15)

        plt.tight_layout()
        plt.savefig(plot_output_png, dpi=300)
        plt.close()
        print(f"📸 Visualizations saved to: {plot_output_png}")
    except Exception as img_err:
        print(f"⚠ Could not generate plots: {img_err}")

    return summary_df


if __name__ == "__main__":
    evaluate_all_models(results_dir="./results")