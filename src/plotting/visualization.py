import math
import matplotlib.pyplot as plt
import seaborn as sns

def plot_target_correlations(df, target, n_high=4, n_low=2, n_columns=2):
    n_plotted = n_high + n_low
    n_rows = math.ceil(n_plotted / n_columns)
    corr_target = df.drop(columns=target).corrwith(df[target]).abs().sort_values(ascending=False)
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(n_columns * 4, n_rows * 3))
    axes = axes.flatten()

    for i in range(n_high):
        sns.scatterplot(data=df, x=corr_target.index[i], y=target, ax=axes[i])
        axes[i].set_title('Pearson correlation coefficient = ' + str(round(corr_target.values[i], 2)))
    
    for i in range(n_low):
        sns.scatterplot(data=df, x=corr_target.index[-i - 1], y=target, ax=axes[n_high + i])
        axes[n_high + i].set_title('Pearson correlation coefficient = ' + str(round(corr_target.values[-i - 1], 2)))

    plt.tight_layout()