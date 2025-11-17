# Import necessary libraries
import pandas as pd
import torch
import torch.nn as nn
import pytorch_lightning as pl
import torchmetrics


"""

## 1.0 RNN Overview

link: https://www.ibm.com/think/topics/recurrent-neural-networks

A **Recurrent Neural Network (RNN)** is a type of artificial neural network designed to recognize patterns in sequences of data, such as time series, speech, text, or any data where the order of the elements matters. 
Unlike traditional feedforward neural networks, RNNs have connections that form directed cycles, allowing them to maintain a 'memory' of previous inputs in the sequence.

In our case, where we are dealing with a dataset of ECG signals, the sequential nature of the data is crucial for accurate classification. 
RNNs are particularly well-suited for this task because they can capture temporal dependencies and patterns in the ECG signals that may indicate different heart conditions.

### 1.1 But how do RNNs work?

RNNs process sequences of data one element at a time, maintaining a hidden state that captures information about previous elements in the sequence. 
This hidden state is updated at each time step based on the current input and the previous hidden state. 
This allows RNNs to learn from the context provided by earlier elements in the sequence, making them effective for tasks like time series classification.

For this project, the RNNs that we will implement are Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU) networks:
- **LSTM:** LSTMs are a type of RNN that can learn long-term dependencies in sequences. 
    They have a more complex architecture than standard RNNs, with memory cells and gating mechanisms that help them retain information over longer periods. 
    This makes LSTMs particularly effective for tasks where the context from earlier in the sequence is important for making predictions.
- **GRU:** GRUs are a simpler alternative to LSTMs that also aim to capture long-term dependencies in sequences. 
    They have fewer parameters than LSTMs, which can make them faster to train while still being effective for many tasks. 
    GRUs use gating mechanisms similar to LSTMs but with a more streamlined architecture.

### 1.2 Methods utilized in the model
In our RNN model implementation, we utilize several key methods to ensure effective training and evaluation:
- **Forward Pass:** The `forward` method defines how the input data flows through the RNN layers and the output layer.
- **Training Step:** The `training_step` method handles the logic for a single training batch, including computing the loss and logging training metrics.
- **Validation Step:** The `validation_step` method manages the logic for a single validation batch, computing the loss and logging validation metrics. 
    (here we dont do backpropagation or weight updates, just evaluation. 
    This happens because we are in validation phase. Note: pytorch lightning handles that automatically, we dont need to code anything for this to happen)
- **Test Step:** The `test_step` method is responsible for evaluating the model on the test dataset, calculating loss and accuracy. 
    (Note: I added predict_step method recently for inference purposes, its similar to test_step but only returns predictions, not loss or accuracy)
- **Configure Optimizers:** The `configure_optimizers` method sets up the optimizer used for training the model.
- **Configure Losses:** The `configure_losses` method defines the loss function used during training and evaluation.
- **Weight Initialization:** The `_init_weights` method initializes the model's weights using specified initialization methods to improve training stability and convergence.   

### 1.3 Metrics
To monitor the model's performance during training and validation, we utilize several metrics from the `torchmetrics` library:
- **Accuracy:** Measures the proportion of correct predictions made by the model.
- **Precision:** Evaluates the accuracy of positive predictions, indicating how many of the predicted positives were actually positive.
- **Recall:** Assesses the model's ability to identify all relevant instances, indicating how many of the actual positives were correctly predicted.
- **F1-Score:** The harmonic mean of precision and recall, providing a balanced measure of the model's performance.

#### 1.4 Logging
We use PyTorch Lightning's `self.log` method to log losses and metrics during training and validation. 
This allows us to track the model's performance over time and make informed decisions about training adjustments.

### 1.5 Model Configuration
The RNN model is designed to be modular and configurable, allowing for easy adjustments to various hyperparameters:
- **Optimizer:** The choice of optimizer can be specified 
    (e.g., Adam, SGD, RMSprop).
- **Loss Function:** The loss function can be selected based on the task requirements 
    (e.g., CrossEntropyLoss).
- **Activation Functions:** Different activation functions can be applied to the output layer 
    (e.g., ReLU, Tanh, Sigmoid).
- **Dropout:** Dropout can be applied between LSTM/GRU layers to prevent overfitting.
- **Weight Initialization:** Various weight initialization methods can be chosen to improve training stability. 
    (e.g., Xavier, He initialization).
- **Neurons Sizes and Layers:** The hidden size and number of layers in the LSTM/GRU can be adjusted to control the model's capacity. 
    (Note: in this implementation we keep the same hidden size for all layers for simplicity).

"""


# link about the rnn model for pytorch lightning: https://lightning.ai/lightning-ai/environments/train-a-recurrent-neural-network-with-pytorch-lightning?section=featured 
# (this talks more about text prediction but the idea is the same, the only difference is that they utilize embedding layer for text data and we dont need that for heartbeat time series data because its numerical data)

class LSTM_GRU_Model(pl.LightningModule):
    """
    PyTorch Lightning model for sequence classification using a simple LSTM architecture. 
    The model consists of LSTM/GRU layers followed by a linear output layer. 
    We utilize plotchmetrics for tracking accuracy, precision, recall, and F1-score during training and validation and self.log for logging losses and metrics.
    In the forward pass, the model processes input sequences through the LSTM/GRU layers and outputs class scores via the linear layer. 
    For that, because we didnt do a transpose in the datamodule, we do it here to have the correct shape for RNN input.
    All the configurations such as optimizer, loss function, and activation functions are modular and can be easily adjusted via hyperparameters.


    Args:
        input_dim (int): Number of features per timestep.
        output_dim (int): Number of output classes.
        learning_rate (float): Learning rate for the optimizer.
        optimizer_name (str): Optimizer type ('adam', 'sgd', 'rmsprop').
        loss_name (str): Loss function ('cross_entropy').
        dropout (float): Dropout rate (applied between LSTM layers if >1 layer).
        weight_initialization (bool): Whether to initialize weights.
        activation_function (str): Activation function for output before linear layer.
        neurons_sizes (int): Hidden size of LSTM.
        layers (int): Number of LSTM layers.
        class_weights (torch.Tensor, optional): Class weights for weighted loss.
        model (str): Type of RNN to use ('LSTM' or 'GRU').
   
    Methods:
        forward: Defines the forward pass.
        training_step: Training logic for a single batch.
        validation_step: Validation logic for a single batch.
        test_step: Testing logic for a single batch.
        configure_optimizers: Sets up the optimizer.
        configure_losses: Sets up the loss function.
        _init_weights: Initializes model weights.
    """

    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 learning_rate: float = 1e-3,
                 optimizer_name: str = "adam",
                 loss_name: str = "cross_entropy",
                 dropout: float = 0.2,
                 #note: batch norm is in hparams but not used in this model, kept for compatibility
                 # (i want to utilize dropout this time, but if you want to use batch norm instead of dropout you can modify the code easily)
                 batch_norm: bool = True, 
                 weight_initialization: bool = True,
                 weight_init_method: str = "he_uniform",
                 activation_function: str = "relu",
                 neurons_sizes: int = 64,
                 layers: int = 3,
                 class_weights: torch.Tensor | None = None,
                 model: str = "LSTM"
                 ):
        super().__init__()
        self.save_hyperparameters() # saves hyperparameters to self.hparams

        # for security is said that saving tensors in hparams is not a good idea 
        # link: https://github.com/Lightning-AI/pytorch-lightning/issues/9022
        self.class_weights = class_weights 

        if model == "LSTM":
            print("LSTM model selected")

            # LSTM layer
            self.layer = nn.LSTM( # This layers will always have the same hidden size for all layers. 
                #I know that in the NN literature its said that its better to have decreasing hidden sizes but to be more simple we will keep it the same for all layers. 
                # Its also better to understand the effect of changing this hyperparameter if we keep it the same for all layers. (i think)
                input_size=input_dim, # since we have univariate time series, input size is 1 
                # (univariate means one feature per timestep and in heartbeat data we have 140 timesteps with one value each. 
                # Because we want to predict the heartbeat class its better to have input size 1 and sequence length 140 
                # than input size 140 and sequence length 1)
                hidden_size=neurons_sizes,
                num_layers=layers,
                # batch first is True to have input shape (batch, seq, feature) instead of (seq, batch, feature)
                # link: https://discuss.pytorch.org/t/could-someone-explain-batch-first-true-in-lstm/15402
                batch_first=True, 
                dropout=dropout if layers > 1 else 0.0
            )
        elif model == "GRU":
            print("GRU model selected")

            # GRU layer
            self.layer = nn.GRU(
                input_size=input_dim,
                hidden_size=neurons_sizes,
                num_layers=layers,
                batch_first=True,
                dropout=dropout if layers > 1 else 0.0
            )
        else:
            raise ValueError(f"Unsupported model type: {model}. Choose 'LSTM' or 'GRU'.")

        # Linear output layer
        self.output_layer = nn.Linear(neurons_sizes, output_dim) # the loss function will handle the softmax internally (its CrossEntropyLoss)
        self.activation = self.configure_activations()

        # Metrics
        self.train_metrics = torchmetrics.MetricCollection(
            {
                "accuracy": torchmetrics.Accuracy(task="multiclass", num_classes=output_dim),
                "precision": torchmetrics.Precision(task="multiclass", num_classes=output_dim, average="macro"),
                "recall": torchmetrics.Recall(task="multiclass", num_classes=output_dim, average="macro"),
                "f1": torchmetrics.F1Score(task="multiclass", num_classes=output_dim, average="macro"),
            }, prefix="train_"
        )

        self.val_metrics = torchmetrics.MetricCollection(
            {
                "accuracy": torchmetrics.Accuracy(task="multiclass", num_classes=output_dim),
                "precision": torchmetrics.Precision(task="multiclass", num_classes=output_dim, average="macro"),
                "recall": torchmetrics.Recall(task="multiclass", num_classes=output_dim, average="macro"),
                "f1": torchmetrics.F1Score(task="multiclass", num_classes=output_dim, average="macro"),
            }, prefix="val_"
        )

        # Epoch metrics storage
        self.train_epoch_metrics = []
        self.val_epoch_metrics = []

        # Loss accumulators
        self._train_loss_sum = 0.0
        self._train_loss_count = 0
        self._val_loss_sum = 0.0
        self._val_loss_count = 0

        # Weight Initialization
        if weight_initialization:
            self.apply(self._init_weights)

    def forward(self, x):
        # Shape becomes [B, 140, 1]
        x = x.transpose(1, 2)  # ECG5000 comes as [B, 1, 140]; RNN expects [B, 140, 1], so we transpose 
        #                           (the column becomes feature dimension) 
        # Note: I know that we could have loaded data directly in that shape but this is more flexible for me because 
        # I don't need to remember to call transpose in datamodule all the time and also if in future 
        # I want to use other datasets like this one I can do it without worring about the shape in datamodule
        # Second Note: Because this is just a transpose operation, it does not add a significant computational cost to the model during training or inference. 
        # But we need to understand that if it was a more complex operation it could have added more computation time. 
        # Also for CNN models this transpose is not needed because CNNs can handle different input shapes more flexibly. 
        # Because of that, in CNN models we dont do this transpose operation and if we dont need it we also avoid it to do in the Datamodule and do it in the model itself (just for RNNs).
        layer_out, _ = self.layer(x)

        last_timestep = layer_out[:, -1, :]
        last_timestep = self.activation(last_timestep)
        out = self.output_layer(last_timestep)
        return out

    def training_step(self, batch):
        # x: (batch_size, seq_len, input_dim), y: (batch_size)
        x, y = batch 
        y_hat = self(x)
        loss_fn = self.configure_losses()
        loss = loss_fn(y_hat, y.long())

        self._train_loss_sum += loss.item()
        self._train_loss_count += 1
        self.log("train_loss", loss, on_epoch=True, prog_bar=True, on_step=False)
        self.log("train_acc", self.train_metrics["train_accuracy"](y_hat, y.long()), prog_bar=True, on_step=False, on_epoch=True)
        self.log("train_precision", self.train_metrics["train_precision"](y_hat, y.long()), prog_bar=True, on_step=False, on_epoch=True)
        self.log("train_recall", self.train_metrics["train_recall"](y_hat, y.long()), prog_bar=True, on_step=False, on_epoch=True)
        self.log("train_f1", self.train_metrics["train_f1"](y_hat, y.long()), prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def on_train_epoch_end(self):
        results = self.train_metrics.compute()
        self.train_metrics.reset()
        avg_train_loss = self._train_loss_sum / self._train_loss_count if self._train_loss_count > 0 else float("nan")
        self._train_loss_sum = 0.0
        self._train_loss_count = 0
        train_row = {k: v.item() for k, v in results.items()}
        train_row["train_loss"] = avg_train_loss
        train_row["epoch"] = int(self.current_epoch)
        self.train_epoch_metrics.append(train_row)

    def validation_step(self, batch):
        x, y = batch
        y_hat = self(x)
        loss_fn = self.configure_losses()
        loss = loss_fn(y_hat, y.long())
        self._val_loss_sum += loss.item()
        self._val_loss_count += 1
        self.log("val_loss", loss, on_epoch=True, prog_bar=True, on_step=False)
        self.log("val_acc", self.val_metrics["val_accuracy"](y_hat, y.long()), prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_precision", self.val_metrics["val_precision"](y_hat, y.long()), prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_recall", self.val_metrics["val_recall"](y_hat, y.long()), prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_f1", self.val_metrics["val_f1"](y_hat, y.long()), prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def on_validation_epoch_end(self):
        results = self.val_metrics.compute()
        self.val_metrics.reset()
        avg_val_loss = self._val_loss_sum / self._val_loss_count if self._val_loss_count > 0 else float("nan")
        self._val_loss_sum = 0.0
        self._val_loss_count = 0
        val_row = {k: v.item() for k, v in results.items()}
        val_row["val_loss"] = avg_val_loss
        val_row["epoch"] = int(self.current_epoch)
        self.val_epoch_metrics.append(val_row)

    def test_step(self, batch):
        x, y = batch
        y_hat = self(x)
        loss_fn = self.configure_losses()
        loss = loss_fn(y_hat, y.long())
        preds = torch.argmax(y_hat, dim=1)
        acc = (preds == y).float().mean()
        self.log("test_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("test_acc", acc, prog_bar=True, on_step=False, on_epoch=True)
        return {"test_loss": loss, "test_acc": acc}
    
    def predict_step(self, batch, batch_idx, dataloader_idx=0): 
        # batch is a list [x, y] from the dataloader
        # We only need x for prediction.
        if isinstance(batch, list):
            x, _ = batch
        else:
            x = batch
        
        # Call forward(x)
        return self(x)


    def _init_weights(self, layer): # link that helped understand weight initialization: https://docs.pytorch.org/docs/stable/nn.init.html (go to the last part of the page)
        """Initialize the weights of the model using specified method."""
        init_methods = {
            "xavier_uniform": lambda w: nn.init.xavier_uniform_(w),
            "xavier_normal": lambda w: nn.init.xavier_normal_(w),
            "he_uniform": lambda w: nn.init.kaiming_uniform_(w, nonlinearity=self.hparams.activation_function),
            "he_normal": lambda w: nn.init.kaiming_normal_(w, nonlinearity=self.hparams.activation_function),
            "zeros": lambda b: nn.init.zeros_(b) # we decided to always initialize biases to zeros
        }

        # do it for Linear layers
        if isinstance(layer, nn.Linear):
            weight_method = self.hparams.weight_init_method.lower()
            init_func = init_methods.get(weight_method, init_methods["xavier_uniform"])
            init_func(layer.weight)

            if layer.bias is not None:
                init_methods["zeros"](layer.bias)


    def configure_optimizers(self):
        optimizers = {
            "adam": torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate), # has rmsprop and momentum concepts
            "sgd": torch.optim.SGD(self.parameters(), lr=self.hparams.learning_rate, momentum=0.9), # with momentum
            "rmsprop": torch.optim.RMSprop(self.parameters(), lr=self.hparams.learning_rate), # has the concept of moving average
            "adagrad": torch.optim.Adagrad(self.parameters(), lr=self.hparams.learning_rate), # this one is better for sparse data
        }
        return optimizers.get(self.hparams.optimizer_name.lower(), optimizers["adam"])

    def configure_losses(self):

        if self.hparams.loss_name.lower() == "weighted_cross_entropy" and self.class_weights is not None:
            return nn.CrossEntropyLoss(weight=self.class_weights.to(self.device))

        losses = {
            "cross_entropy": nn.CrossEntropyLoss(), # default
            "weighted_cross_entropy": nn.CrossEntropyLoss(),  # handled above with class_weights
        }

        return losses.get(self.hparams.loss_name.lower(), nn.CrossEntropyLoss())

    def configure_activations(self):
        activations = {
            "relu": nn.ReLU(), # default
            "tanh": nn.Tanh(), # its between -1 and 1
            "sigmoid": nn.Sigmoid(), # between 0 and 1
            "leakyrelu": nn.LeakyReLU(), # to avoid dying relu problem
        }
        return activations.get(self.hparams.activation_function.lower(), nn.ReLU())



