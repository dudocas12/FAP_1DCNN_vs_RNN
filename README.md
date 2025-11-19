# 1D-CNN vs LSTM/GRU on Time Series DataSet
## Introduction: 

This project goal is to compare a 1D-CNN to a RNN model and how they perform on the ECG5000 dataset.
In order to achieve our final results, we did a thorough data analysis and tried to understand the dataset and what each class represented, as well as understanding the dataset peculiarities.

We also did a study about the use of Oversampling (SMOTE) on the dataset and the different approaches we could take.

Finally, we did an extensive grid search in order to filter out the best parameters for each architechture as well as a compreensive analysis to how each hyperparameter affected the model's performance.

At the very end, we built the best models with the findings we got from the investigation above.

## Structure:
The natural reading of this project follows the following structure: 
* main.ipynb: This is where we understand and prepare the dataset to be used on the following notebooks.
* SMOTE_tests.ipynb: This is where we developed some theories we had about the use of Oversampling on the dataset.
* Hyperparameters_test.ipynb: This is where most of the project centers. In this notebook, we did a huge grid search on all the main hyperparameters of both models and a direct comparison between them. It's also where we wrote our findings and conclusions.

## Modules:
* LSTM_GRU_Model.py: This is where the model and it's method is constructed. Is also accompained by some thorough explaination of how it works.
* CNN_Model.py: This is where the model and it's method is constructed. Similarly to the module above, it's also accompained by some thorough explaination of how it works.
* Show_Class.py: This is the module responsible for showing the accuracies and losses of the different tests. It also has a thorough explaination of how it works.


## How to get the necessary libraries:

* pip install -r "requirements.
