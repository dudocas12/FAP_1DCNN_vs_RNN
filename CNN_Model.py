# Import necessary libraries
import pytorch_lightning as pl
import torch
from torch import nn
import torch.nn.functional as F
import torchmetrics


'''
# 1.0 1D-CNN Overview
Link: https://machinelearningmastery.com/how-to-develop-convolutional-neural-network-models-for-time-series-forecasting/

A **Convolutional Neural Network (CNN)** is a type of artificial neural network famous for its power in image and video processing (using 2D or 3D convolutions).
A 1D-CNN, however, is a specific adaptation of this architecture designed to recognize patterns in sequential data, such as time series or text. 
Unlike RNNs which maintain a memory, 1D-CNNs are 'feedforward' networks. They use filters (or kernels) that slide across the sequence to identify local temporal features or 'motifs' in the data.

In our case, where we are dealing with a dataset of ECG signals, a 1D-CNN is particularly well-suited for this task since it can learn to detect specific, short-term patterns, regardless of where they appear in the 140-step sequence.
They are highly efficient at learning these 'shape-based' features, which are often the key indicators for classifying different heart conditions.

### 1.1 But how do 1D-CNNs work?

A 1D-CNN processes the sequence by sliding one or more kernels (small filters, e.g., of size 5 or 7) across the 140 time steps. Each kernel is a small set of weights trained to "activate" when it sees a specific local pattern.
The output of this "convolution" is a new set of sequences called feature maps, which highlight where in the signal these patterns were found. These feature maps are then typically down-sampled by a Pooling layer (like MaxPool1d).
This pooling step makes the model more efficient and robust by keeping only the strongest signal for each detected pattern, effectively summarizing the features. Finally, a standard classifier (a Linear layer) uses these summarized features to make the final classification.

### 1.2 Methods utilized in the model
In our 1D-CNN implementation, we utilize several key methods to ensure effective training and evaluation:
- **Forward Pass:** The `forward` method defines how the input data flows through the CNN layers and the output layer.
- **Training Step:** The `training_step` method handles the logic for a single training batch, including computing the loss and logging training metrics.
- **Validation Step:** The `validation_step` method manages the logic for a single validation batch, computing the loss and logging validation metrics. 
- **Test Step:** The `test_step` method is responsible for evaluating the model on the test dataset, calculating loss and accuracy. 
- **Predict Step:** The `predict_step` method is used during inference to generate predictions on new, unseen data.
- **Shared Step:** The `_shared_step` method is a helper function that contains the common logic for the forward pass and loss calculation, used by `training_step`, `validation_step`, and `test_step` to avoid code repetition.
- **Configuration Methods:** `configure_optimizers`, `configure_losses`, and `configure_activations` are helper methods used to define the optimizer, loss function, and activation functions based on the hyperparameters provided when initializing the model.
- **Weight Initialization:** The `_init_weights` method is applied during initialization to set the initial weights of the convolutional and linear layers, which can help improve training stability and convergence.

### 1.3 Metrics
To monitor the model's performance during training and validation, we utilize several metrics from the `torchmetrics` library:
- **Accuracy:** Measures the proportion of correct predictions made by the model.
- **Precision:** Evaluates the accuracy of positive predictions, indicating how many of the predicted positives were actually positive.
- **Recall:** Assesses the model's ability to identify all relevant instances, indicating how many of the actual positives were correctly predicted.
- **F1-Score:** The harmonic mean of precision and recall, providing a balanced measure of the model's performance.

### 1.4 Model Configuration
The 1D-CNN model is designed to be configurable, allowing for adjustments to various hyperparameters:
- **Optimizer:** The choice of optimizer can be specified 
    (e.g., Adam, SGD, RMSprop).
- **Loss Function:** The loss function can be selected based on the task requirements 
    (e.g., CrossEntropyLoss, WeightedCrossEntropyLoss).
- **Activation Functions:** Different activation functions can be applied 
    (e.g., ReLU, Tanh, LeakyReLU).
- **Dropout:** Dropout is applied within the classifier to prevent overfitting.
- **Weight Initialization:** Various weight initialization methods can be chosen 
    (e.g., Xavier, He initialization).
- **CNN Parameters:** The number of input/output channels and the kernel size can be adjusted.
- **Classifier Parameters:** The number of features in the hidden fully connected layer (`fc_features`) can be changed.
'''
class BaselineCNN(pl.LightningModule):
    """
    PyTorch Lightning model for sequence classification using a simple 1D CNN architecture.

    Args:
        in_channels (int): Number of input channels (features) for the Conv1d layer.
        num_classes (int): Number of output classes.
        out_channels (int): Number of output channels (filters) for the Conv1d layer.
        kernel_size (int): Size of the 1D convolutional kernel.
        learning_rate (float): Learning rate for the optimizer.
        fc_features (int): Number of features in the hidden fully connected layer.
        dropout_p (float): Dropout probability.
        class_weights (torch.Tensor, optional): Class weights for weighted loss.
        loss_name (str): Loss function ('cross_entropy', 'weighted_cross_entropy').
        optimizer_name (str): Optimizer type ('adam', 'sgd', 'rmsprop', 'adagrad', 'adamw').
        activation_function (str): Activation function ('relu', 'tanh', 'sigmoid', 'leaky_relu').
        weight_initialization (bool): Whether to initialize weights.
        weight_init_method (str): Method for weight initialization ('xavier_uniform', 'xavier_normal', 'he_uniform', 'he_normal').

    Methods:
        forward: Defines the forward pass.
        training_step: Training logic for a single batch.
        validation_step: Validation logic for a single batch.
        test_step: Testing logic for a single batch.
        configure_optimizers: Sets up the optimizer.
        configure_losses: Sets up the loss function.
        _init_weights: Initializes model weights.
    """
    
    def __init__(self, in_channels=1, num_classes=5, 
                 out_channels=16, kernel_size=5, learning_rate=1e-3,
                 fc_features=32, dropout_p=0.3, class_weights=None,
                 loss_name="cross_entropy", optimizer_name="adam", 
                 activation_function="relu",
                 weight_initialization: bool = True,
                 weight_init_method: str = "he_uniform"):
        
        super().__init__()
        self.save_hyperparameters() 

        self.activation = self.configure_activations()

        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels=self.hparams.in_channels, 
                      out_channels=self.hparams.out_channels,
                      kernel_size=self.hparams.kernel_size,
                      padding="same"),
            self.activation,
            nn.MaxPool1d(kernel_size=2, stride=2)
        )

        dummy_x = torch.randn(1, self.hparams.in_channels, 140)
        conv_output = self.conv_block(dummy_x)
        flattened_size = conv_output.view(1, -1).shape[1]

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=flattened_size, out_features=self.hparams.fc_features), 
            self.activation,
            nn.Dropout(self.hparams.dropout_p),
            nn.Linear(in_features=self.hparams.fc_features, out_features=self.hparams.num_classes)
        )

        task = "multiclass"
        metrics = torchmetrics.MetricCollection({
            "accuracy": torchmetrics.Accuracy(task=task, num_classes=num_classes),
            "precision": torchmetrics.Precision(task=task, num_classes=num_classes, average="macro"),
            "recall": torchmetrics.Recall(task=task, num_classes=num_classes, average="macro"),
            "f1": torchmetrics.F1Score(task=task, num_classes=num_classes, average="macro"),
        })
        self.train_metrics = metrics.clone(prefix='train_')
        self.val_metrics = metrics.clone(prefix='val_')
        self.test_metrics = metrics.clone(prefix='test_')

        if self.hparams.weight_initialization:
            self.apply(self._init_weights)

    def configure_activations(self):
        activations = {"relu": nn.ReLU(), "tanh": nn.Tanh(), "sigmoid": nn.Sigmoid(), "leaky_relu": nn.LeakyReLU()}
        return activations.get(self.hparams.activation_function.lower(), nn.ReLU())

    def configure_losses(self):
        weights = self.hparams.class_weights.to(self.device) if self.hparams.class_weights is not None else None
        if self.hparams.loss_name.lower() == "weighted_cross_entropy" and weights is not None:
            return nn.CrossEntropyLoss(weight=weights)
        return nn.CrossEntropyLoss()

    def configure_optimizers(self):
        optimizers = {
            "adam": torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate),
            "sgd": torch.optim.SGD(self.parameters(), lr=self.hparams.learning_rate, momentum=0.9),
            "rmsprop": torch.optim.RMSprop(self.parameters(), lr=self.hparams.learning_rate),
            "adagrad": torch.optim.Adagrad(self.parameters(), lr=self.hparams.learning_rate),
            "adamw": torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate),
        }
        return optimizers.get(self.hparams.optimizer_name.lower(), optimizers["adam"])

    def forward(self, x):
        x = self.conv_block(x)
        logits = self.classifier(x)
        return logits

    def _shared_step(self, batch):
        x, y = batch
        logits = self(x)
        loss_fn = self.configure_losses()
        loss = loss_fn(logits, y)
        return loss, logits, y

    def training_step(self, batch, batch_idx):
        loss, logits, y = self._shared_step(batch)
        self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log_dict(self.train_metrics(logits, y), on_step=False, on_epoch=True, prog_bar=False)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, logits, y = self._shared_step(batch)
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log_dict(self.val_metrics(logits, y), on_step=False, on_epoch=True, prog_bar=True)

    def test_step(self, batch, batch_idx):
        loss, logits, y = self._shared_step(batch)
        self.log('test_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log_dict(self.test_metrics(logits, y), on_step=False, on_epoch=True, prog_bar=True)
        return self.test_metrics.compute()

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        if isinstance(batch, list):
            x, _ = batch
        else:
            x = batch
        return self(x)

    def _init_weights(self, layer):
        """Initialize the weights of the model using specified method."""
        init_methods = {
            "xavier_uniform": lambda w: nn.init.xavier_uniform_(w),
            "xavier_normal": lambda w: nn.init.xavier_normal_(w),
            "he_uniform": lambda w: nn.init.kaiming_uniform_(w, nonlinearity=self.hparams.activation_function),
            "he_normal": lambda w: nn.init.kaiming_normal_(w, nonlinearity=self.hparams.activation_function),
            "zeros": lambda b: nn.init.zeros_(b) # we decided to always initialize biases to zeros
        }

        # Handle Conv1d and Linear layers
        if isinstance(layer, (nn.Linear, nn.Conv1d)):
            weight_method = self.hparams.weight_init_method.lower()
            # Default to he_uniform if method not found, as it's good for ReLU
            init_func = init_methods.get(weight_method, init_methods["he_uniform"])
            init_func(layer.weight)

            if layer.bias is not None:
                init_methods["zeros"](layer.bias)