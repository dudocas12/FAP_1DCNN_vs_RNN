import os
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

#plotty link: https://plotly.com/python/line-charts/

class ShowPlots:
    """
    Shows metrics from one or multiple CSVs with optional custom names.
    
    Args:
        csv_files (str or list of str): path(s) to CSV file(s)
        names (list of str): optional custom names for each CSV

    Methods:
        plot_all(): plots accuracy and loss for all CSVs with dropdown to switch between them or show all.
        plot_metric(title, train_col, val_col): plots a specific metric (accuracy or loss) with hover showing values and dropdown to switch CSVs.
    """

    def __init__(self, csv_files, names=None ): #names its not required
        if isinstance(csv_files, str): # to put a single csv into a list of csvs
            csv_files = [csv_files]

        self.dfs = [] # here we hold the dataframes from each csv
        self.names = names if names else [f"CSV {i+1}" for i in range(len(csv_files))] # default names

        print(len(self.names), len(csv_files))

        for file in csv_files: # read and preprocess each csv to dataframe
            if not os.path.exists(file):
                print(f"CSV file not found: {file} - skipping. (probably the model crashed before creating it)")
                continue
            df = pd.read_csv(file)
            df = df.groupby("epoch").first().reset_index() # if for some reason there are multiple entries for the same epoch or they are not sorted, we fix that here
            self.dfs.append(df)

        # Define color palette
        self.colors = px.colors.qualitative.Plotly # this is the default plotly color palette (we normally utilize 1 color per csv so this is enough)

    def plot_all(self):
        """Plots accuracy and loss for all CSVs with dropdown to switch between them or show all."""
        # train_acc or train_accuracy
        if "train_acc" in self.dfs[0].columns:
            self._plot_metric("accuracy", "train_acc", "val_acc")
        else:
            self._plot_metric("accuracy", "train_accuracy", "val_accuracy")
        self._plot_metric("loss", "train_loss", "val_loss")

    def _plot_metric(self, title, train_col, val_col): 
        """Plots a specific metric (accuracy or loss) with hover showing values and dropdown to switch CSVs."""
        fig = go.Figure()
        buttons = []
        total_traces = 0
        traces_per_csv = []

        for i, df in enumerate(self.dfs):
            color = self.colors[i % len(self.colors)]
            indices_this_csv = []

            # Train trace
            if train_col in df.columns:
                fig.add_trace(go.Scatter(
                    x=df["epoch"], y=df[train_col],
                    name=f"{self.names[i]} (Train)",
                    line=dict(dash='dash', color=color),
                    visible=(i==0),
                    hovertemplate=f'Epoch: %{{x}}<br>Train {title}: %{{y}}<extra></extra>'
                ))
                indices_this_csv.append(total_traces)
                total_traces += 1

            # Val trace
            if val_col in df.columns:
                fig.add_trace(go.Scatter(
                    x=df["epoch"], y=df[val_col],
                    name=f"{self.names[i]} (Val)",
                    line=dict(color=color),
                    visible=(i==0),
                    hovertemplate=f'Epoch: %{{x}}<br>Val {title}: %{{y}}<extra></extra>'
                ))
                indices_this_csv.append(total_traces)
                total_traces += 1

            traces_per_csv.append(indices_this_csv)

        # Dropdown buttons
        if total_traces > 1:
            buttons.append(dict(label="All", method="update", args=[{"visible": [True]*total_traces}]))
            for i, indices in enumerate(traces_per_csv):
                mask = [False]*total_traces
                for idx in indices:
                    mask[idx] = True
                buttons.append(dict(label=self.names[i], method="update", args=[{"visible": mask}]))

        fig.update_layout(
            title=f"{title.capitalize()} Progression",
            xaxis_title="Epoch",
            yaxis_title=title.capitalize(),
            updatemenus=[dict(buttons=buttons, direction="down", x=0.01, xanchor="left", y=1.15, yanchor="top")] if buttons else [],
            template="plotly_white",
            height=500
        )
        fig.show()

